"""Unit tests for neuroclamp.analysis.passive_properties.

Covers subthreshold detection on flat traces, the choice of sweep and the
errors of the run-level analysis, and exponential fitting on synthetic step
responses. The runs here hold analytic RC responses rather than simulated
ones; tests that drive a real HH simulation live in
tests/integration/test_passive_properties_simulation.py.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import pytest

from neuroclamp.analysis.passive_properties import (
    _SPIKE_GUARD_POST_MS,
    analyze_passive_properties,
    density_to_absolute_c_m,
    density_to_absolute_r_in,
    is_subthreshold,
    longest_subthreshold_run,
)
from neuroclamp.clamp_simulations import SimulationResult
from neuroclamp.neuron import Neuron
from neuroclamp.protocols import build_current_protocol, build_voltage_protocol
from neuroclamp.protocols.clamp_protocol import ClampProtocol, CurrentStepProtocol
from neuroclamp.runs import ClampRun

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = 0.025  # ms — matches SIM_SAMPLING_FREQ = 40 kHz
_PRE_MS = 50.0
_STIM_MS = 200.0
_POST_MS = 50.0


def _make_time(duration_ms: float) -> np.ndarray:
    """Create a time array from 0 to duration_ms with dt = 0.025 ms.

    Args:
        duration_ms: Total duration in ms.

    Returns:
        1-D float array of time points in ms.
    """
    return np.arange(0.0, duration_ms, _DT)


def _flat_trace(
    duration_ms: float = 100.0, v: float = -65.0
) -> tuple[np.ndarray, np.ndarray]:
    """Create a constant-voltage trace.

    Args:
        duration_ms: Total duration in ms.
        v: Voltage level in mV.

    Returns:
        Tuple of (time, voltage) arrays.
    """
    t = _make_time(duration_ms)
    return t, np.full_like(t, v)


_V_REST = -65.0  # mV


def _step_protocol(
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float = 1.0,
    *,
    pre_ms: float = _PRE_MS,
    stim_ms: float = _STIM_MS,
    post_ms: float = _POST_MS,
) -> CurrentStepProtocol:
    """Build a current-clamp Step protocol at the simulator's sampling rate.

    Args:
        min_stimulus: Step current of the first sweep in µA/cm².
        max_stimulus: Step current of the last sweep in µA/cm².
        stimulus_step: Spacing between step currents in µA/cm².
        pre_ms: Baseline before the step in ms.
        stim_ms: Step duration in ms.
        post_ms: Time after the step in ms.

    Returns:
        The protocol.
    """
    protocol = build_current_protocol(
        "Step",
        pre_stimulus_duration=pre_ms,
        stimulus_duration=stim_ms,
        post_stimulus_duration=post_ms,
        min_stimulus=min_stimulus,
        max_stimulus=max_stimulus,
        stimulus_step=stimulus_step,
    )
    assert isinstance(protocol, CurrentStepProtocol)
    return protocol


def _rc_run(
    neuron: Neuron,
    protocol: ClampProtocol,
    *,
    r_in: float = 5.0,
    tau_ms: float = 10.0,
    spikes: Mapping[int, Sequence[float]] | None = None,
) -> ClampRun:
    """Build a run whose sweeps hold the ideal RC response to each step.

    Each sweep rests at ``_V_REST``, charges toward ``_V_REST + r_in · I`` with
    time constant ``tau_ms`` during the step, and relaxes back after it.

    Args:
        neuron: The neuron the run records.
        protocol: The protocol; its step levels give the currents, and a
            protocol without levels gives a flat trace.
        r_in: Input resistance in kΩ·cm².
        tau_ms: Membrane time constant in ms.
        spikes: Times in ms of spikes to add, by sweep index.

    Returns:
        The run.
    """
    time = protocol.time_ms
    start, end = protocol.stimulus_window_ms
    results = np.zeros(
        protocol.stimulus.shape, dtype=[("time", "f8"), ("voltage", "f8")]
    )
    results["time"] = time
    for index, level in enumerate(protocol.step_levels):
        deflection = r_in * (level or 0.0)
        charging = 1.0 - np.exp(-np.clip(time - start, 0.0, None) / tau_ms)
        at_end = 1.0 - np.exp(-(end - start) / tau_ms)
        relaxing = at_end * np.exp(-np.clip(time - end, 0.0, None) / tau_ms)
        voltage = _V_REST + deflection * np.where(time < end, charging, relaxing)
        for center in (spikes or {}).get(index, ()):
            _inject_spike(voltage, time, center_ms=center)
        results["voltage"][index] = voltage
    return ClampRun(
        neuron=neuron, protocol=protocol, results=cast("SimulationResult", results)
    )


# ---------------------------------------------------------------------------
# is_subthreshold
# ---------------------------------------------------------------------------


def test_is_subthreshold_flat_trace() -> None:
    """Flat constant-voltage trace contains no spikes and is subthreshold."""
    time, voltage = _flat_trace(duration_ms=100.0, v=-65.0)
    assert is_subthreshold(time, voltage) is True


# ---------------------------------------------------------------------------
# longest_subthreshold_run
# ---------------------------------------------------------------------------


def _inject_spike(voltage: np.ndarray, time: np.ndarray, center_ms: float) -> None:
    """Inject a brief synthetic spike around ``center_ms`` into a flat voltage trace.

    The spike is a 1 ms-wide +30 mV pulse — sharp enough to read as a
    threshold-crossing event for ``analyze_aps`` at the default
    ``dvdt_threshold=20`` mV/ms.

    Args:
        voltage: Voltage trace to modify in place.
        time: Time axis aligned with ``voltage``.
        center_ms: Center of the spike in ms.
    """
    mask = (time >= center_ms) & (time < center_ms + 1.0)
    voltage[mask] = 30.0


def test_longest_subthreshold_run_no_spikes_returns_whole_trace() -> None:
    """A spike-free trace returns the full ``(0, N)`` index range."""
    time, voltage = _flat_trace(duration_ms=200.0)
    run = longest_subthreshold_run(time, voltage)
    assert run == (0, time.size)


def test_longest_subthreshold_run_one_spike_returns_trailing_gap() -> None:
    """One early spike leaves a long trailing spike-free segment past the AHP guard."""
    time, voltage = _flat_trace(duration_ms=500.0)
    _inject_spike(voltage, time, center_ms=50.0)

    run = longest_subthreshold_run(time, voltage)

    assert run is not None
    start_idx, stop_idx = run
    # The recovered segment must start well after the spike's peak time +
    # the post-guard window.
    assert float(time[start_idx]) >= 50.0 + _SPIKE_GUARD_POST_MS
    assert stop_idx == time.size
    # And it should cover most of the remaining trace duration.
    assert float(time[stop_idx - 1] - time[start_idx]) > 400.0


def test_longest_subthreshold_run_spikes_throughout_returns_none() -> None:
    """Tightly-packed spikes leave no spike-free span; the function returns ``None``."""
    time, voltage = _flat_trace(duration_ms=300.0)
    # Refractory at 40 kHz is 1 ms, so 5 ms spacing is comfortably resolved.
    # Spaced 5 ms apart, guard windows (~22 ms wide) fully overlap into one
    # merged excision interval — and we start at 1 ms and extend past the end
    # of the trace so the leading and trailing gaps both collapse to empty.
    for center in np.arange(1.0, 305.0, 5.0):
        _inject_spike(voltage, time, center_ms=float(center))

    assert longest_subthreshold_run(time, voltage) is None


# ---------------------------------------------------------------------------
# density_to_absolute conversion helpers
# ---------------------------------------------------------------------------


def test_density_to_absolute_r_in_basic() -> None:
    """R_n [MΩ] = R_in [kΩ·cm²] / area [cm²] / 1000."""
    # R_in 20 kΩ·cm² ÷ 20×10⁻⁶ cm² ÷ 1000 = 1000 MΩ
    assert density_to_absolute_r_in(20.0, 20e-6) == pytest.approx(1000.0)


def test_density_to_absolute_r_in_none_area_returns_none() -> None:
    """``area_cm2=None`` returns ``None`` from density_to_absolute_r_in."""
    assert density_to_absolute_r_in(20.0, None) is None


@pytest.mark.parametrize("area", [0.0, -1e-6])
def test_density_to_absolute_r_in_non_positive_area_returns_none(
    area: float,
) -> None:
    """Zero or negative area returns ``None`` instead of inf / a negative value."""
    assert density_to_absolute_r_in(20.0, area) is None


def test_density_to_absolute_c_m_basic() -> None:
    """C [pF] = C_m [µF/cm²] × area [cm²] × 1e6."""
    # 1.0 µF/cm² × 20×10⁻⁶ cm² × 1e6 = 20 pF
    assert density_to_absolute_c_m(1.0, 20e-6) == pytest.approx(20.0)


def test_density_to_absolute_c_m_none_returns_none() -> None:
    """``c_m_uf_cm2=None`` returns ``None``."""
    assert density_to_absolute_c_m(None, 20e-6) is None


def test_density_to_absolute_c_m_none_area_returns_none() -> None:
    """``area_cm2=None`` returns ``None``."""
    assert density_to_absolute_c_m(1.0, None) is None


# ---------------------------------------------------------------------------
# analyze_passive_properties — measurement
# ---------------------------------------------------------------------------


def test_recovers_input_resistance_and_tau(hh_model: Neuron) -> None:
    """The fit recovers the RC response's input resistance and time constant."""
    run = _rc_run(hh_model, _step_protocol(-2.0, -2.0), r_in=5.0, tau_ms=10.0)
    props = analyze_passive_properties(run).properties
    assert props.fit_converged is True
    assert props.time_constant == pytest.approx(10.0, rel=0.05)
    assert props.input_resistance == pytest.approx(5.0, rel=0.05)


def test_membrane_capacitance_is_tau_over_input_resistance(hh_model: Neuron) -> None:
    """Derived Cₘ = τ / R_in matches the analytically expected value."""
    run = _rc_run(hh_model, _step_protocol(-2.0, -2.0), r_in=5.0, tau_ms=8.0)
    props = analyze_passive_properties(run).properties
    assert props.membrane_capacitance == pytest.approx(8.0 / 5.0, rel=0.05)


@pytest.mark.parametrize("level", [-2.0, 1.0])
def test_input_resistance_is_positive_for_either_direction(
    hh_model: Neuron, level: float
) -> None:
    """Depolarizing and hyperpolarizing steps both give a positive R_in.

    Args:
        hh_model: Neuron recorded by the run.
        level: Step current in µA/cm².
    """
    run = _rc_run(hh_model, _step_protocol(level, level))
    assert analyze_passive_properties(run).properties.input_resistance > 0.0


def test_reports_the_sweep_and_its_current(hh_model: Neuron) -> None:
    """The result names the sweep it measured and that sweep's step current."""
    run = _rc_run(hh_model, _step_protocol(-3.0, 3.0, 1.5))
    result = analyze_passive_properties(run)
    assert result.sweep_index == 1
    assert result.current_step == pytest.approx(-1.5)


def test_without_area_leaves_absolute_values_none(hh_model: Neuron) -> None:
    """A neuron without a membrane area gives density values only."""
    neuron = dataclasses.replace(hh_model, area_cm2=None)
    props = analyze_passive_properties(
        _rc_run(neuron, _step_protocol(-2.0, -2.0))
    ).properties
    assert props.input_resistance_mohm is None
    assert props.membrane_capacitance_pf is None
    assert props.area_cm2 is None
    assert props.input_resistance == pytest.approx(5.0, rel=0.05)


def test_with_area_gives_absolute_values(hh_model: Neuron) -> None:
    """A neuron's membrane area gives matching absolute MΩ and pF values."""
    area = 20e-6
    neuron = dataclasses.replace(hh_model, area_cm2=area)
    props = analyze_passive_properties(
        _rc_run(neuron, _step_protocol(-2.0, -2.0), tau_ms=8.0)
    ).properties
    assert props.area_cm2 == pytest.approx(area)
    assert props.input_resistance_mohm == pytest.approx(
        props.input_resistance / area / 1000.0
    )
    assert props.membrane_capacitance is not None
    assert props.membrane_capacitance_pf == pytest.approx(
        props.membrane_capacitance * area * 1e6
    )
    # τ_m = R_n × C identity: in absolute units τ_m [ms] = R_n [MΩ] × C [pF] / 1000
    assert props.input_resistance_mohm is not None
    assert props.membrane_capacitance_pf is not None
    tau_from_absolute = (
        props.input_resistance_mohm * props.membrane_capacitance_pf / 1000.0
    )
    assert tau_from_absolute == pytest.approx(props.time_constant, rel=1e-9)


def test_tau_is_invariant_to_area(hh_model: Neuron) -> None:
    """τ_m is identical whether or not the neuron declares its area."""
    protocol = _step_protocol(-2.0, -2.0)
    density = analyze_passive_properties(
        _rc_run(dataclasses.replace(hh_model, area_cm2=None), protocol, tau_ms=8.0)
    )
    absolute = analyze_passive_properties(
        _rc_run(dataclasses.replace(hh_model, area_cm2=15e-6), protocol, tau_ms=8.0)
    )
    assert density.properties.time_constant == absolute.properties.time_constant


def test_longer_fit_window_is_used(hh_model: Neuron) -> None:
    """A slow time constant is recovered with a fit window long enough for it."""
    run = _rc_run(hh_model, _step_protocol(-2.0, -2.0), tau_ms=50.0)
    props = analyze_passive_properties(run, max_fit_window_ms=150.0).properties
    assert props.time_constant == pytest.approx(50.0, rel=0.05)


# ---------------------------------------------------------------------------
# analyze_passive_properties — choice of sweep
# ---------------------------------------------------------------------------


def test_chooses_smallest_step_and_prefers_hyperpolarizing(hh_model: Neuron) -> None:
    """Of steps -2 … 2, the -1 step is measured: smallest, negative on a tie."""
    result = analyze_passive_properties(_rc_run(hh_model, _step_protocol(-2.0, 2.0)))
    assert result.sweep_index == 1
    assert result.current_step == pytest.approx(-1.0)


def test_skips_a_sweep_that_fires_during_its_step(hh_model: Neuron) -> None:
    """When the -1 step fires, the +1 step of the same size is measured instead."""
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={1: [100.0]})
    result = analyze_passive_properties(run)
    assert result.sweep_index == 3
    assert result.current_step == pytest.approx(1.0)


def test_skips_a_sweep_that_fires_in_its_baseline(hh_model: Neuron) -> None:
    """A spike before the step rules the sweep out."""
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={1: [20.0]})
    assert analyze_passive_properties(run).sweep_index == 3


def test_ignores_spikes_after_the_step(hh_model: Neuron) -> None:
    """A rebound spike after the step's end does not rule the sweep out."""
    end = _PRE_MS + _STIM_MS
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={1: [end + 10.0]})
    assert not is_subthreshold(run.results[1]["time"], run.results[1]["voltage"])
    assert analyze_passive_properties(run).sweep_index == 1


def test_skips_a_spike_that_starts_in_the_step_and_peaks_after_it(
    hh_model: Neuron,
) -> None:
    """A spike that starts just before the step's end rules the sweep out."""
    end = _PRE_MS + _STIM_MS
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={1: [end - 0.5]})
    assert analyze_passive_properties(run).sweep_index == 3


def test_skips_a_depolarizing_sweep_that_fires_after_its_step(
    hh_model: Neuron,
) -> None:
    """A spike after a depolarizing step counts: the step drove the cell to it.

    The -1 step fires during the step and the +1 step just after it, so the
    -2 step is measured.
    """
    end = _PRE_MS + _STIM_MS
    spikes = {1: [100.0], 3: [end + 1.0]}
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes=spikes)
    assert analyze_passive_properties(run).sweep_index == 0


def test_measures_a_given_sweep(hh_model: Neuron) -> None:
    """A sweep that is asked for is measured, even when a smaller one exists."""
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0))
    result = analyze_passive_properties(run, 4)
    assert result.sweep_index == 4
    assert result.current_step == pytest.approx(2.0)
    assert result.properties.input_resistance == pytest.approx(5.0, rel=0.05)


def test_given_sweep_ignores_spikes_after_the_step(hh_model: Neuron) -> None:
    """A given sweep with a rebound spike after its step is measured."""
    end = _PRE_MS + _STIM_MS
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={0: [end + 10.0]})
    assert analyze_passive_properties(run, 0).sweep_index == 0


@pytest.mark.parametrize("sweep", [5, -1])
def test_rejects_a_sweep_out_of_range(hh_model: Neuron, sweep: int) -> None:
    """A sweep index outside the run, negative ones included, is an error.

    Args:
        hh_model: Neuron recorded by the run.
        sweep: The out-of-range index.
    """
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0))
    with pytest.raises(ValueError, match="outside the run's 5 sweep"):
        analyze_passive_properties(run, sweep)


def test_rejects_a_given_depolarizing_sweep_that_fires_after_its_step(
    hh_model: Neuron,
) -> None:
    """A given depolarizing sweep with a spike after its step is an error."""
    end = _PRE_MS + _STIM_MS
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={3: [end + 1.0]})
    with pytest.raises(ValueError, match=r"Sweep 3 \(1 µA/cm²\) fires with its step"):
        analyze_passive_properties(run, 3)


@pytest.mark.parametrize("sweep", [True, 1.0])
def test_rejects_a_sweep_that_is_not_an_integer(
    hh_model: Neuron, sweep: object
) -> None:
    """A ``bool`` or a float is not taken as a sweep index.

    Args:
        hh_model: Neuron recorded by the run.
        sweep: The non-integer index.
    """
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0))
    with pytest.raises(TypeError, match="sweep index must be an integer"):
        analyze_passive_properties(run, cast("int", sweep))


def test_reports_a_numpy_sweep_index_as_a_plain_int(hh_model: Neuron) -> None:
    """A NumPy integer is accepted and stored as a builtin ``int``."""
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0))
    result = analyze_passive_properties(run, np.int64(4))
    assert type(result.sweep_index) is int
    assert result.sweep_index == 4


def test_rejects_a_given_sweep_without_current(hh_model: Neuron) -> None:
    """The zero-current sweep has no passive response to measure."""
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0))
    with pytest.raises(ValueError, match="Sweep 2 injects no current"):
        analyze_passive_properties(run, 2)


def test_rejects_a_given_sweep_that_fires(hh_model: Neuron) -> None:
    """A given sweep that fires during its step is an error, not a fallback."""
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes={1: [100.0]})
    with pytest.raises(
        ValueError, match=r"Sweep 1 \(-1 µA/cm²\) fires before its step ends"
    ):
        analyze_passive_properties(run, 1)


# ---------------------------------------------------------------------------
# analyze_passive_properties — runs with no measurable sweep
# ---------------------------------------------------------------------------


def test_rejects_a_voltage_clamp_run(hh_model: Neuron) -> None:
    """A voltage-clamp Step run has no current steps to measure."""
    protocol = build_voltage_protocol("Step")
    with pytest.raises(ValueError, match="Voltage Clamp Step protocol"):
        analyze_passive_properties(_rc_run(hh_model, protocol))


def test_rejects_a_current_ramp_run(hh_model: Neuron) -> None:
    """A current ramp is not a Step run."""
    protocol = build_current_protocol("Ramp")
    with pytest.raises(ValueError, match="Current Clamp Ramp protocol"):
        analyze_passive_properties(_rc_run(hh_model, protocol))


def test_rejects_a_run_without_baseline(hh_model: Neuron) -> None:
    """A step that starts at 0 ms leaves no resting voltage to measure from."""
    run = _rc_run(hh_model, _step_protocol(-1.0, -1.0, pre_ms=0.0))
    with pytest.raises(ValueError, match="no baseline before its step"):
        analyze_passive_properties(run)


def test_rejects_a_step_that_is_too_short(hh_model: Neuron) -> None:
    """A 1 ms step is shorter than the 2 ms the measurement needs."""
    run = _rc_run(hh_model, _step_protocol(-1.0, -1.0, stim_ms=1.0))
    with pytest.raises(ValueError, match="The step lasts 1 ms.*at least 2 ms"):
        analyze_passive_properties(run)


def test_rejects_a_run_without_current(hh_model: Neuron) -> None:
    """A run whose only sweep injects no current has nothing to measure."""
    run = _rc_run(hh_model, _step_protocol(0.0, 0.0))
    with pytest.raises(ValueError, match="Every sweep of the run injects no current"):
        analyze_passive_properties(run)


def test_rejects_a_run_that_fires_in_every_step(hh_model: Neuron) -> None:
    """A cell that fires during every step has no passive response."""
    spikes = {index: [100.0] for index in range(5)}
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes=spikes)
    with pytest.raises(
        ValueError,
        match=r"fires with the step in every sweep with current "
        r"\(-2, -1, 1, 2 µA/cm²\)",
    ):
        analyze_passive_properties(run)


def test_rejects_a_run_that_fires_spontaneously(hh_model: Neuron) -> None:
    """A cell that fires before the step in every sweep is told to use the test.

    Smaller steps cannot help a spontaneously firing cell, so the error says
    so and points to ``run_membrane_test``.
    """
    spikes = {index: [20.0] for index in range(5)}
    run = _rc_run(hh_model, _step_protocol(-2.0, 2.0), spikes=spikes)
    with pytest.raises(
        ValueError, match="fires spontaneously before the step.*run_membrane_test"
    ):
        analyze_passive_properties(run)
