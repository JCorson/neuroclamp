"""The fixed set of measurements that compares a neuron with recorded cells.

Every measurement is made as in the recordings the targets come from: from rest,
with no channel blocked except in the membrane test, and with steps sized to the
cell instead of fixed currents. A fixed current would move a leaky and a tight
cell by different voltages, and sag depends on the voltage reached.
"""

import dataclasses
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from neuroclamp import (
    ClampRun,
    Neuron,
    analyze_run_aps,
    build_current_protocol,
    compute_sag_point,
    find_starting_point,
    run_membrane_test,
    simulate_current_clamp,
    starting_state,
)
from neuroclamp.analysis import SagPoint, SpikeMetrics
from neuroclamp.analysis import units as u
from neuroclamp.constants import STEP_PROTOCOL

from ._limits import MAX_CURRENT_UA_PER_CM2, VOLTAGE_BOUND_MV, reaches_voltage_bound

#: Unit of each metric.
METRIC_UNITS: dict[str, str] = {
    "resting_potential": u.MV["unit"],
    "time_constant": u.MS["unit"],
    "sag_ratio": u.UNITLESS["unit"],
    "input_resistance": u.MOHM["unit"],
    "rheobase": "pA",
    "spike_threshold": u.MV["unit"],
    "half_width": u.MS["unit"],
}

#: Baseline before a step and recording after it, in ms. The recording after the
#: step completes a spike that starts near its end.
_PRE_MS = 100.0
_POST_MS = 50.0

#: First current tried in a search, in µA/cm².
_FIRST_CURRENT = 0.1

#: Relative precision of the rheobase, and the absolute one in µA/cm² that ends
#: the search in a cell that fires at almost no current.
_RHEOBASE_PRECISION = 0.01
_RHEOBASE_FLOOR = 1e-4

#: Relative error accepted in the peak deflection.
_DEFLECTION_TOLERANCE = 0.02

#: Steps tried by scaling the current in proportion to the deflection, which finds
#: the step of a nearly passive membrane at once, and by halving the interval
#: after that, which also finds it when the deflection is far from proportional.
_SCALING_TRIES = 5
_HALVING_TRIES = 20

#: Longest half-width in ms that is an action potential's. A cell that fails to
#: repolarize gives a depolarization of tens of ms that is not a spike.
_MAX_HALF_WIDTH_MS = 10.0

#: Least rise in mV of the peak voltage between steps this fraction below and above
#: the rheobase. An action potential is all-or-none, so its peak rises steeply
#: there, in some cells over a few percent of the current. A large current also
#: charges a membrane without Na⁺ channels past 0 mV, but there the peak grows
#: gradually, or it passes 0 mV already below the rheobase.
_MIN_PEAK_JUMP_MV = 10.0
_PEAK_JUMP_SPAN = 0.05

#: Least distance in mV from rest to a measurable spike threshold. In a very leaky
#: cell the current itself charges the membrane faster than the rate of rise that
#: defines the threshold, which then appears to lie at rest.
_MIN_THRESHOLD_ABOVE_REST_MV = 1.0


@dataclass(frozen=True)
class Conditions:
    """How the recordings behind a set of targets were made.

    Attributes:
        step_duration: Duration of the current steps in ms.
        deflection: Peak hyperpolarization in mV of the step that gives the sag
            ratio and the input resistance.
        dvdt_threshold: Rate of rise in mV/ms that defines the spike threshold.
        temperature: Recording temperature in K. The neuron is simulated at it,
            because cooling slows the gates and so widens the spikes.
    """

    step_duration: float = field(metadata=u.MS)
    deflection: float = field(metadata=u.MV)
    dvdt_threshold: float
    temperature: float = field(metadata=u.KELVIN)


@dataclass(frozen=True)
class Measurement:
    """One measured metric.

    Attributes:
        metric: Key in :data:`METRIC_UNITS`, which gives the unit.
        value: The value, or ``None`` when the neuron has none.
        undefined_reason: Why there is no value, else ``None``.
    """

    metric: str
    value: float | None
    undefined_reason: str | None = None


@dataclass(frozen=True)
class BatteryResult:
    """The measurements of one neuron.

    Attributes:
        measurements: The measurements, keyed by metric.
        sweep_count: Sweeps simulated to make them.
    """

    measurements: dict[str, Measurement]
    sweep_count: int


class _Undefined(Exception):
    """A measurement that the neuron does not allow; the message says why."""


@dataclass(frozen=True)
class _StepResponse:
    """The response to a depolarizing step.

    Attributes:
        peak: Highest voltage in mV up to the end of the step.
        spikes: The action potentials that start during the step.
        at_limit: Whether the voltage reached the simulator's limit, so that the
            spikes are not physiological.
    """

    peak: float
    spikes: tuple[SpikeMetrics, ...]
    at_limit: bool


class _Bench:
    """A neuron being recorded, with a count of the sweeps used."""

    def __init__(self, neuron: Neuron, conditions: Conditions) -> None:
        """Set up the recording.

        Args:
            neuron: The neuron.
            conditions: How to record it.
        """
        self.neuron = dataclasses.replace(neuron, T=conditions.temperature)
        self.conditions = conditions
        self.sweep_count = 0

    def require_rest(self) -> float:
        """Return the resting potential.

        Returns:
            The potential in mV.

        Raises:
            _Undefined: If the neuron has no stable resting potential.
        """
        start = find_starting_point(self.neuron)
        if not start.stable:
            raise _Undefined(
                "The neuron has no stable resting potential: it fires or drifts "
                "without a stimulus."
            )
        return float(start.v)

    def step(self, current: float, post: float = 0.0) -> ClampRun:
        """Record one current step from rest.

        Args:
            current: Amplitude in µA/cm².
            post: Time recorded after the step in ms.

        Returns:
            The run, with one sweep.
        """
        protocol = build_current_protocol(
            STEP_PROTOCOL,
            min_stimulus=current,
            max_stimulus=current,
            stimulus_step=0.0,
            pre_stimulus_duration=_PRE_MS,
            stimulus_duration=self.conditions.step_duration,
            post_stimulus_duration=post,
        )
        state = starting_state(self.neuron)
        self.sweep_count += 1
        results = simulate_current_clamp(
            self.neuron, protocol.stimulus, initial_state=state
        )
        return ClampRun(
            neuron=self.neuron, protocol=protocol, results=results, initial_state=state
        )

    def depolarize(self, current: float) -> _StepResponse:
        """Record the response to a depolarizing step.

        Args:
            current: Amplitude in µA/cm².

        Returns:
            The response, with thresholds at the conditions' rate of rise.
        """
        run = self.step(current, _POST_MS)
        _, end = run.protocol.stimulus_window_ms
        voltage = run.results["voltage"][0]
        found = analyze_run_aps(run, dvdt_threshold=self.conditions.dvdt_threshold)
        # The width comparison is also false for a width that is not a number.
        spikes = tuple(
            spike
            for spike in found.per_sweep[0].spikes
            if spike.upstroke_start_time < end
            and spike.half_width <= _MAX_HALF_WIDTH_MS
        )
        return _StepResponse(
            peak=float(voltage[run.protocol.time_ms < end].max()),
            spikes=spikes,
            at_limit=reaches_voltage_bound(voltage),
        )

    def hyperpolarize(self, current: float) -> SagPoint | None:
        """Record the response to a hyperpolarizing step.

        Args:
            current: Amplitude in µA/cm², negative.

        Returns:
            The deflection and sag, or ``None`` if the neuron fires or its
            voltage reaches the simulator's limit.
        """
        run = self.step(current)
        voltage = run.results["voltage"][0]
        if reaches_voltage_bound(voltage):
            return None
        start, end = run.protocol.stimulus_window_ms
        time, spikes = run.results["time"][0], analyze_run_aps(run).per_sweep[0]
        point = compute_sag_point(time, voltage, spikes, current, start, end)
        return None if point.sag_ratio is None else point


def _absolute(
    neuron: Neuron, metric: str, convert: Callable[[float], float]
) -> Measurement:
    """Convert a per-area value to the value of the whole cell.

    Args:
        neuron: The neuron.
        metric: The metric.
        convert: Returns the absolute value for an area in cm².

    Returns:
        The measurement, undefined when the neuron declares no area.
    """
    if neuron.area_cm2 is None:
        return Measurement(metric, None, "The preset declares no membrane area.")
    return Measurement(metric, convert(neuron.area_cm2))


def _rest(bench: _Bench) -> tuple[Measurement, ...]:
    """Measure the resting potential.

    Args:
        bench: The recording.

    Returns:
        The measurement.
    """
    return (Measurement("resting_potential", bench.require_rest()),)


def _membrane(bench: _Bench) -> tuple[Measurement, ...]:
    """Measure the membrane time constant with the gated channels blocked.

    Args:
        bench: The recording.

    Returns:
        The measurement.

    Raises:
        _Undefined: If the membrane test cannot measure the neuron.
    """
    bench.sweep_count += 1
    try:
        passive = run_membrane_test(bench.neuron)
    except ValueError as exc:
        raise _Undefined(str(exc)) from exc
    return (Measurement("time_constant", passive.time_constant),)


def _find_deflection(bench: _Bench) -> SagPoint:
    """Find the hyperpolarizing step that gives the set peak deflection.

    The currents known to be too weak and too strong always bracket the step.
    A step that makes the neuron fire counts as too strong.

    Args:
        bench: The recording.

    Returns:
        The response to the step.

    Raises:
        _Undefined: If no accepted current gives the deflection.
    """
    target = bench.conditions.deflection
    weak, strong = 0.0, math.inf
    current = _FIRST_CURRENT
    for tries in range(_SCALING_TRIES + _HALVING_TRIES):
        point = bench.hyperpolarize(-current)
        scaled = math.inf
        if point is None or point.baseline_voltage is None:
            strong = current
        else:
            deflection = point.baseline_voltage - point.peak_voltage
            if abs(deflection - target) <= _DEFLECTION_TOLERANCE * target:
                return point
            scaled = current * target / deflection
            if deflection < target:
                weak = current
            else:
                strong = current
        if weak < scaled < strong and tries < _SCALING_TRIES:
            current = scaled
        elif math.isinf(strong):
            current = 2.0 * weak
        else:
            current = (weak + strong) / 2.0
        if current > MAX_CURRENT_UA_PER_CM2:
            break
    raise _Undefined(
        f"No step was found that hyperpolarizes the neuron by {target:g} mV "
        "without making it fire."
    )


def _hyperpolarization(bench: _Bench) -> tuple[Measurement, ...]:
    """Measure sag and input resistance on a step of the set peak deflection.

    Args:
        bench: The recording.

    Returns:
        The measurements.

    Raises:
        _Undefined: If no accepted current gives the deflection.
    """
    bench.require_rest()
    point = _find_deflection(bench)
    assert point.baseline_voltage is not None
    resistance = (
        point.steady_state_voltage - point.baseline_voltage
    ) / point.current_step
    return (
        Measurement("sag_ratio", point.sag_ratio),
        # kΩ·cm² over cm² is kΩ.
        _absolute(
            bench.neuron, "input_resistance", lambda area: resistance / area * 1e-3
        ),
    )


def _first_spike(bench: _Bench) -> tuple[Measurement, ...]:
    """Measure the rheobase, and the action potentials of the step at rheobase.

    The current doubles until the neuron fires, then the interval between the
    highest silent and the lowest firing step is halved. Searching from below
    finds the rheobase also in a neuron that stops firing at high currents.

    The threshold and the half-width are means over the action potentials of that
    step, usually one.

    Args:
        bench: The recording.

    Returns:
        The measurements.

    Raises:
        _Undefined: If no accepted current makes the neuron fire.
    """
    rest = bench.require_rest()
    silent, firing = 0.0, _FIRST_CURRENT
    while not ((response := bench.depolarize(firing)).spikes or response.at_limit):
        silent, firing = firing, 2.0 * firing
        if firing > MAX_CURRENT_UA_PER_CM2:
            raise _Undefined(f"No step up to {silent:g} µA/cm² evokes a spike.")
    while firing - silent > max(_RHEOBASE_PRECISION * firing, _RHEOBASE_FLOOR):
        middle = (silent + firing) / 2.0
        tried = bench.depolarize(middle)
        if tried.spikes or tried.at_limit:
            firing, response = middle, tried
        else:
            silent = middle
    if response.at_limit:
        raise _Undefined(
            f"The lowest step that excites the neuron, {firing:.3g} µA/cm², drives "
            f"its voltage to the simulator's ±{VOLTAGE_BOUND_MV:g} mV limit."
        )
    below, above = (
        bench.depolarize(firing * (1.0 + sign * _PEAK_JUMP_SPAN)).peak
        for sign in (-1, 1)
    )
    if below > 0.0 or above - below < _MIN_PEAK_JUMP_MV:
        raise _Undefined(
            "The neuron fires no action potential: its response grows gradually "
            f"with the current up to {firing:.3g} µA/cm²."
        )

    threshold = float(np.mean([spike.threshold_voltage for spike in response.spikes]))
    return (
        # µA/cm² times cm² is µA.
        _absolute(bench.neuron, "rheobase", lambda area: firing * area * 1e6),
        Measurement("spike_threshold", threshold)
        if threshold - rest >= _MIN_THRESHOLD_ABOVE_REST_MV
        else Measurement(
            "spike_threshold",
            None,
            "The current itself charges the membrane faster than the rate of rise "
            "that defines the threshold.",
        ),
        Measurement(
            "half_width", float(np.mean([s.half_width for s in response.spikes]))
        ),
    )


#: The metrics that each recording gives.
_RECORDINGS: dict[tuple[str, ...], Callable[[_Bench], tuple[Measurement, ...]]] = {
    ("resting_potential",): _rest,
    ("time_constant",): _membrane,
    ("sag_ratio", "input_resistance"): _hyperpolarization,
    ("rheobase", "spike_threshold", "half_width"): _first_spike,
}


def measure(
    neuron: Neuron, conditions: Conditions, metrics: Iterable[str]
) -> BatteryResult:
    """Measure a neuron, making only the recordings the metrics need.

    The simulator has no noise, so repeating a call gives the same result.

    Args:
        neuron: The neuron.
        conditions: How to record it.
        metrics: Keys in :data:`METRIC_UNITS`.

    Returns:
        A measurement for every metric asked for. A metric the neuron does not
        have, such as the rheobase of a pacemaker, has no value but a reason.

    Raises:
        ValueError: If a metric is unknown.
    """
    wanted = set(metrics)
    if unknown := wanted - METRIC_UNITS.keys():
        raise ValueError(f"unknown metrics: {', '.join(sorted(unknown))}")
    bench = _Bench(neuron, conditions)
    measurements: dict[str, Measurement] = {}
    for names, record in _RECORDINGS.items():
        if wanted.isdisjoint(names):
            continue
        try:
            made = record(bench)
        except _Undefined as exc:
            made = tuple(Measurement(name, None, str(exc)) for name in names)
        measurements |= {m.metric: m for m in made if m.metric in wanted}
    return BatteryResult(measurements, bench.sweep_count)
