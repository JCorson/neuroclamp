"""The fixed set of measurements that compares a neuron with recorded cells.

Every measurement is made as in the recordings the targets come from: from rest,
with no channel blocked except in the membrane test, and with steps sized to the
cell instead of fixed currents. A fixed current would move a leaky and a tight
cell by different voltages, and sag depends on the voltage reached.
"""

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
from neuroclamp.analysis import units as u
from neuroclamp.analysis.ap_metrics import SpikeMetrics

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

#: Relative and absolute (µA/cm²) precision of the rheobase.
_RHEOBASE_PRECISION = 0.01
_RHEOBASE_FLOOR = 1e-3

#: Relative error accepted in the peak deflection, and the tries to reach it.
_DEFLECTION_TOLERANCE = 0.02
_DEFLECTION_TRIES = 20

#: Longest half-width in ms that is an action potential's. A cell that fails to
#: repolarize gives a depolarization of tens of ms that is not a spike.
_MAX_HALF_WIDTH_MS = 10.0

#: Least distance in mV from rest to the threshold of an action potential. Without
#: Na⁺ channels a large current charges the membrane past 0 mV and K⁺ channels cut
#: the response short, so it has the width of a spike, but it rises from rest.
_MIN_THRESHOLD_ABOVE_REST_MV = 1.0


@dataclass(frozen=True)
class Conditions:
    """How the recordings behind a set of targets were made.

    Attributes:
        step_duration: Duration of the current steps in ms.
        deflection: Peak hyperpolarization in mV of the step that gives the sag
            ratio and the input resistance.
        dvdt_threshold: Rate of rise in mV/ms that defines the spike threshold.
    """

    step_duration: float = field(metadata=u.MS)
    deflection: float = field(metadata=u.MV)
    dvdt_threshold: float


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


class _Bench:
    """A neuron being recorded, with a count of the sweeps used."""

    def __init__(self, neuron: Neuron, conditions: Conditions) -> None:
        """Set up the recording.

        Args:
            neuron: The neuron.
            conditions: How to record it.
        """
        self.neuron = neuron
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

    def step(self, current: float) -> ClampRun:
        """Record one current step from rest.

        Args:
            current: Amplitude in µA/cm².

        Returns:
            The run, with one sweep.

        Raises:
            _Undefined: If the voltage reaches the simulator's limit.
        """
        protocol = build_current_protocol(
            "Step",
            min_stimulus=current,
            max_stimulus=current,
            stimulus_step=0.0,
            pre_stimulus_duration=_PRE_MS,
            stimulus_duration=self.conditions.step_duration,
            post_stimulus_duration=_POST_MS,
        )
        state = starting_state(self.neuron)
        self.sweep_count += 1
        results = simulate_current_clamp(
            self.neuron, protocol.stimulus, initial_state=state
        )
        if reaches_voltage_bound(results["voltage"]):
            raise _Undefined(
                f"A step of {current:.3g} µA/cm² drives the voltage to the "
                f"simulator's ±{VOLTAGE_BOUND_MV:g} mV limit."
            )
        return ClampRun(
            neuron=self.neuron, protocol=protocol, results=results, initial_state=state
        )

    def step_spikes(self, current: float) -> list[SpikeMetrics]:
        """Return the action potentials that start during a step.

        Args:
            current: Amplitude in µA/cm².

        Returns:
            The spikes, with thresholds at the conditions' rate of rise.

        Raises:
            _Undefined: If the voltage reaches the simulator's limit.
        """
        run = self.step(current)
        _, end = run.protocol.stimulus_window_ms
        spikes = (
            analyze_run_aps(run, dvdt_threshold=self.conditions.dvdt_threshold)
            .per_sweep[0]
            .spikes
        )
        # The width comparison is also false for a width that is not a number.
        return [
            spike
            for spike in spikes
            if spike.upstroke_start_time < end
            and spike.half_width <= _MAX_HALF_WIDTH_MS
        ]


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


def _hyperpolarization(bench: _Bench) -> tuple[Measurement, ...]:
    """Measure sag and input resistance on a step of the set peak deflection.

    The current is scaled by the ratio of the wanted to the measured deflection
    until they agree. That converges because deflection grows steadily with
    current, in proportion for a passive membrane.

    Args:
        bench: The recording.

    Returns:
        The measurements.

    Raises:
        _Undefined: If no current gives the deflection, or the neuron fires.
    """
    bench.require_rest()
    target = bench.conditions.deflection
    current = -_FIRST_CURRENT
    for _ in range(_DEFLECTION_TRIES):
        run = bench.step(current)
        start, end = run.protocol.stimulus_window_ms
        point = compute_sag_point(
            run.results["time"][0],
            run.results["voltage"][0],
            analyze_run_aps(run).per_sweep[0],
            current,
            start,
            end,
        )
        if point.baseline_voltage is None or point.sag_ratio is None:
            raise _Undefined("The neuron fires during a hyperpolarizing step.")
        deflection = point.baseline_voltage - point.peak_voltage
        if abs(deflection - target) <= _DEFLECTION_TOLERANCE * target:
            resistance = (point.steady_state_voltage - point.baseline_voltage) / current
            return (
                Measurement("sag_ratio", point.sag_ratio),
                # kΩ·cm² over cm² is kΩ.
                _absolute(
                    bench.neuron,
                    "input_resistance",
                    lambda area: resistance / area * 1e-3,
                ),
            )
        current *= target / deflection
        if abs(current) > MAX_CURRENT_UA_PER_CM2:
            break
    raise _Undefined(f"No current step hyperpolarizes the neuron by {target:g} mV.")


def _first_spike(bench: _Bench) -> tuple[Measurement, ...]:
    """Measure the rheobase, and the action potentials of the step at rheobase.

    The current doubles until the neuron fires, then the interval between the
    highest silent and the lowest firing step is halved. Searching from below
    finds the rheobase also in a neuron that stops firing at high currents.

    Args:
        bench: The recording.

    Returns:
        The measurements.

    Raises:
        _Undefined: If no accepted current makes the neuron fire.
    """
    rest = bench.require_rest()
    silent, firing = 0.0, _FIRST_CURRENT
    while not (spikes := bench.step_spikes(firing)):
        silent, firing = firing, 2.0 * firing
        if firing > MAX_CURRENT_UA_PER_CM2:
            raise _Undefined(f"No step up to {silent:g} µA/cm² evokes a spike.")
    while firing - silent > max(_RHEOBASE_PRECISION * firing, _RHEOBASE_FLOOR):
        middle = (silent + firing) / 2.0
        found = bench.step_spikes(middle)
        if found:
            firing, spikes = middle, found
        else:
            silent = middle
    if spikes[0].threshold_voltage - rest < _MIN_THRESHOLD_ABOVE_REST_MV:
        raise _Undefined(
            f"The neuron fires no action potential: {firing:.3g} µA/cm² only "
            "charges its membrane."
        )

    return (
        # µA/cm² times cm² is µA.
        _absolute(bench.neuron, "rheobase", lambda area: firing * area * 1e6),
        Measurement(
            "spike_threshold",
            float(np.mean([spike.threshold_voltage for spike in spikes])),
        ),
        Measurement(
            "half_width", float(np.mean([spike.half_width for spike in spikes]))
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
    """
    wanted = set(metrics)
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
