"""Unit tests for neuroclamp.analysis.hyperpolarization with synthetic traces.

All tests use hand-crafted voltage traces, alone or in hand-built runs, to
verify the pure computation logic in isolation from the ODE solver.
"""

import numpy as np
import pytest

from neuroclamp import ClampProtocol, Neuron, analyze_run_aps, build_current_protocol
from neuroclamp.analysis.ap_metrics import analyze_aps
from neuroclamp.analysis.hyperpolarization import (
    HyperpolarizationAnalysisResult,
    SagPoint,
    analyze_hyperpolarization,
    compute_sag_point,
)
from neuroclamp.constants import STEP_PROTOCOL
from tests._runs import run_with_spikes

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT_MS = 0.025  # 40 kHz sampling


def _make_time(duration_ms: float) -> np.ndarray:
    """Return a uniformly spaced time array in ms.

    Args:
        duration_ms: Total duration of the trace in ms.

    Returns:
        1-D array of time values from 0 to ``duration_ms`` (exclusive) at
        40 kHz resolution.
    """
    return np.arange(0.0, duration_ms, _DT_MS)


def _flat_step_voltage(
    time: np.ndarray,
    v_rest: float,
    v_step: float,
    stim_start_ms: float,
    stim_end_ms: float,
) -> np.ndarray:
    """Build a voltage trace that instantly steps to v_step and stays flat.

    No sag, no rebound — ideal passive response.

    Args:
        time: Time axis in ms.
        v_rest: Resting (pre- and post-step) voltage in mV.
        v_step: Voltage during the step window in mV.
        stim_start_ms: Step onset in ms.
        stim_end_ms: Step offset in ms.

    Returns:
        Voltage array in mV the same length as ``time``.
    """
    v = np.full_like(time, v_rest)
    mask = (time >= stim_start_ms) & (time < stim_end_ms)
    v[mask] = v_step
    return v


def _sag_voltage(
    time: np.ndarray,
    v_rest: float,
    v_peak: float,
    v_steady: float,
    stim_start_ms: float,
    stim_end_ms: float,
    tau_ms: float = 30.0,
) -> np.ndarray:
    """Build a voltage trace with exponential sag from peak toward steady-state.

    Within the step window the voltage starts at ``v_peak`` and decays
    exponentially toward ``v_steady`` with time constant ``tau_ms``.

    Args:
        time: Time axis in ms.
        v_rest: Resting voltage before and after the step (mV).
        v_peak: Initial hyperpolarization peak (most negative voltage, mV).
        v_steady: Steady-state voltage during the step (mV, less negative than
            peak).
        stim_start_ms: Step onset in ms.
        stim_end_ms: Step offset in ms.
        tau_ms: Time constant of the exponential recovery in ms.

    Returns:
        Voltage array in mV the same length as ``time``.
    """
    v = np.full_like(time, v_rest)
    mask = (time >= stim_start_ms) & (time < stim_end_ms)
    t_step = time[mask] - stim_start_ms
    v[mask] = v_steady + (v_peak - v_steady) * np.exp(-t_step / tau_ms)
    return v


def _add_spike(
    voltage: np.ndarray,
    time: np.ndarray,
    spike_time_ms: float,
    spike_width_ms: float = 1.0,
    spike_peak_mv: float = 30.0,
    threshold_mv: float = -40.0,
) -> np.ndarray:
    """Insert a synthetic action potential into a voltage trace.

    Inserts a narrow Gaussian-shaped spike centered at ``spike_time_ms``.
    The spike is placed on top of the existing trace, so the baseline
    reflects the surrounding voltage.

    Args:
        voltage: Voltage array to modify (copy is returned, original unchanged).
        time: Time axis in ms, same length as ``voltage``.
        spike_time_ms: Center of the spike in ms.
        spike_width_ms: Standard deviation of the Gaussian in ms.
        spike_peak_mv: Target peak of the spike in mV.
        threshold_mv: Threshold voltage used to set spike amplitude.

    Returns:
        New voltage array with the spike inserted.
    """
    v = voltage.copy()
    gaussian = np.exp(-0.5 * ((time - spike_time_ms) / spike_width_ms) ** 2)
    v += (spike_peak_mv - threshold_mv) * gaussian
    return v


# ---------------------------------------------------------------------------
# compute_sag_point
# ---------------------------------------------------------------------------


def test_compute_sag_point_flat_no_sag() -> None:
    """Flat hyperpolarizing step with no Ih produces zero sag amplitude.

    The steady-state voltage equals the peak voltage for a perfectly flat
    step (constant displacement, no drift).
    """
    time = _make_time(200.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, 50.0, 150.0)

    pt = compute_sag_point(time, voltage, analyze_aps(time, voltage), -5.0, 50.0, 150.0)

    assert pt.current_step == pytest.approx(-5.0)
    assert pt.peak_voltage == pytest.approx(-85.0, abs=0.1)
    assert pt.steady_state_voltage == pytest.approx(-85.0, abs=0.1)
    assert pt.sag_amplitude == pytest.approx(0.0, abs=0.2)
    assert pt.rebound_spike_count == 0


def test_compute_sag_point_with_sag() -> None:
    """Exponential recovery toward steady-state produces the correct sag amplitude.

    With v_peak=−90 mV and v_steady=−75 mV, the sag amplitude should be 15 mV
    (steady_state − peak = −75 − (−90) = 15 mV).
    """
    time = _make_time(300.0)
    voltage = _sag_voltage(time, -65.0, -90.0, -75.0, 50.0, 250.0, tau_ms=20.0)

    pt = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -10.0, 50.0, 250.0
    )

    assert pt.sag_amplitude == pytest.approx(15.0, abs=0.5)
    assert pt.peak_voltage == pytest.approx(-90.0, abs=0.2)
    assert pt.steady_state_voltage == pytest.approx(-75.0, abs=0.5)
    assert pt.rebound_spike_count == 0


def test_compute_sag_point_rebound_spike_in_window() -> None:
    """A spike placed within the rebound window is counted as a rebound spike.

    The default rebound window is 50 ms post step-offset.  A spike at
    stim_end + 10 ms should be detected.
    """
    stim_start, stim_end = 50.0, 250.0
    time = _make_time(400.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, stim_start, stim_end)
    voltage = _add_spike(voltage, time, spike_time_ms=stim_end + 10.0)

    pt = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, stim_start, stim_end
    )

    assert pt.rebound_spike_count == 1


def test_compute_sag_point_counts_spikes_before_the_step() -> None:
    """Spikes before the step count as pre-stimulus, not as rebound spikes."""
    stim_start, stim_end = 50.0, 250.0
    time = _make_time(400.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, stim_start, stim_end)
    voltage = _add_spike(voltage, time, spike_time_ms=20.0)
    voltage = _add_spike(voltage, time, spike_time_ms=35.0)

    pt = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, stim_start, stim_end
    )

    assert pt.pre_stimulus_spike_count == 2
    assert pt.rebound_spike_count == 0


def test_compute_sag_point_empty_step_raises() -> None:
    """A step that holds no samples raises instead of failing on an empty array."""
    time = _make_time(200.0)
    voltage = np.full_like(time, -65.0)
    with pytest.raises(ValueError, match="holds no samples"):
        compute_sag_point(time, voltage, analyze_aps(time, voltage), -5.0, 50.0, 50.0)


def test_compute_sag_point_empty_steady_state_portion_raises() -> None:
    """A steady-state fraction too small to hold a sample raises."""
    time = _make_time(200.0)
    voltage = _flat_step_voltage(time, -65.0, -80.0, 50.0, 150.0)
    with pytest.raises(ValueError, match="steady_state_fraction"):
        compute_sag_point(
            time,
            voltage,
            analyze_aps(time, voltage),
            -5.0,
            50.0,
            150.0,
            steady_state_fraction=0.0,
        )


def test_compute_sag_point_spike_outside_rebound_window_not_counted() -> None:
    """A spike beyond the 50 ms rebound window is not counted as a rebound spike."""
    stim_start, stim_end = 50.0, 250.0
    time = _make_time(500.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, stim_start, stim_end)
    voltage = _add_spike(voltage, time, spike_time_ms=stim_end + 60.0)

    pt = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, stim_start, stim_end
    )

    assert pt.rebound_spike_count == 0


def test_compute_sag_point_spike_during_step_not_counted_as_rebound() -> None:
    """A spike occurring during the step is not counted as a rebound spike."""
    stim_start, stim_end = 50.0, 250.0
    time = _make_time(400.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, stim_start, stim_end)
    voltage = _add_spike(voltage, time, spike_time_ms=stim_start + 20.0)

    pt = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, stim_start, stim_end
    )

    assert pt.rebound_spike_count == 0


def test_compute_sag_point_multiple_rebound_spikes() -> None:
    """Multiple spikes within the rebound window are all counted."""
    stim_start, stim_end = 50.0, 250.0
    time = _make_time(500.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, stim_start, stim_end)
    for spike_t in [stim_end + 5.0, stim_end + 15.0, stim_end + 30.0]:
        voltage = _add_spike(voltage, time, spike_time_ms=spike_t)

    pt = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, stim_start, stim_end
    )

    assert pt.rebound_spike_count == 3


def test_compute_sag_point_custom_rebound_window() -> None:
    """A narrow custom rebound window excludes spikes outside it.

    With rebound_window_ms=5 only the spike at step_end+3 ms is inside the
    window; the spike at step_end+10 ms is excluded.
    """
    stim_start, stim_end = 50.0, 250.0
    time = _make_time(500.0)
    voltage = _flat_step_voltage(time, -65.0, -85.0, stim_start, stim_end)
    voltage = _add_spike(voltage, time, spike_time_ms=stim_end + 3.0)
    voltage = _add_spike(voltage, time, spike_time_ms=stim_end + 10.0)

    pt = compute_sag_point(
        time,
        voltage,
        analyze_aps(time, voltage),
        -5.0,
        stim_start,
        stim_end,
        rebound_window_ms=5.0,
    )

    assert pt.rebound_spike_count == 1


def test_compute_sag_point_sag_amplitude_is_non_negative() -> None:
    """sag_amplitude is always ≥ 0 (steady-state cannot be more negative than peak).

    For a true hyperpolarizing step the peak is the minimum, so
    steady_state ≥ peak and sag_amplitude ≥ 0.
    """
    time = _make_time(200.0)
    voltage = _flat_step_voltage(time, -65.0, -80.0, 50.0, 150.0)

    pt = compute_sag_point(time, voltage, analyze_aps(time, voltage), -3.0, 50.0, 150.0)

    assert pt.sag_amplitude >= 0.0


# ---------------------------------------------------------------------------
# Baseline voltage and sag ratio
# ---------------------------------------------------------------------------


def _passive_voltage(time: np.ndarray, tau_ms: float) -> np.ndarray:
    """Build a passive exponential response to a step from 50 to 250 ms.

    Args:
        time: Time axis in ms.
        tau_ms: Membrane time constant in ms.

    Returns:
        Voltage in mV, relaxing from -65 toward -85 mV during the step and
        back at -65 mV outside it.
    """
    v = np.full_like(time, -65.0)
    mask = (time >= 50.0) & (time < 250.0)
    v[mask] = -85.0 + 20.0 * np.exp(-(time[mask] - 50.0) / tau_ms)
    return v


def _sag_point_of(time: np.ndarray, voltage: np.ndarray) -> SagPoint:
    """Measure a sweep whose step lasts from 50 to 250 ms.

    Args:
        time: Time axis in ms.
        voltage: Membrane voltage in mV.

    Returns:
        The sweep's sag point, with spikes detected at the default thresholds.
    """
    return compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, 50.0, 250.0
    )


def test_sag_ratio_matches_the_formula() -> None:
    """The ratio is the fraction of the peak deflection that relaxes back.

    From -65 mV, a peak of -90 and a steady state of -75 mV give
    (-75 + 90) / (-65 + 90) = 0.6.
    """
    time = _make_time(300.0)
    point = _sag_point_of(
        time, _sag_voltage(time, -65.0, -90.0, -75.0, 50.0, 250.0, tau_ms=5.0)
    )
    assert point.baseline_voltage == pytest.approx(-65.0)
    assert point.sag_ratio == pytest.approx(0.6)


def test_sag_ratio_is_zero_for_a_settled_passive_step() -> None:
    """A passive response that reaches steady state has no sag."""
    time = _make_time(300.0)
    point = _sag_point_of(time, _passive_voltage(time, tau_ms=10.0))
    assert point.sag_ratio == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("tau_ms", "upper_bound"),
    [(40.0, 0.004), (200.0, 0.075), (20_000.0, 0.075)],
)
def test_sag_ratio_of_an_unsettled_passive_step_is_small(
    tau_ms: float, upper_bound: float
) -> None:
    """A passive step cut short has a ratio within its documented bounds.

    Args:
        tau_ms: Membrane time constant; the step lasts 200 ms.
        upper_bound: The largest ratio documented for that time constant.
    """
    time = _make_time(300.0)
    ratio = _sag_point_of(time, _passive_voltage(time, tau_ms)).sag_ratio
    assert ratio is not None
    assert 0.0 < ratio < upper_bound


def test_no_samples_before_the_step_gives_no_baseline_or_ratio() -> None:
    """A trace that starts with the step has no baseline to measure from."""
    time = _make_time(300.0)
    voltage = _sag_voltage(time, -65.0, -90.0, -75.0, 0.0, 250.0)
    point = compute_sag_point(
        time, voltage, analyze_aps(time, voltage), -5.0, 0.0, 250.0
    )
    assert point.baseline_voltage is None
    assert point.sag_ratio is None
    assert point.sag_amplitude > 0.0


@pytest.mark.parametrize(
    ("spike_time_ms", "has_baseline", "has_ratio"),
    [(20.0, False, False), (150.0, True, False), (265.0, True, True)],
    ids=["before", "during", "rebound"],
)
def test_spikes_before_or_during_the_step_give_no_ratio(
    spike_time_ms: float, has_baseline: bool, has_ratio: bool
) -> None:
    """Only a spike after the step leaves the passive response measurable.

    Spikes are detected on a flat trace, since the detector would take the
    synthetic step's instantaneous offset for the start of a rebound spike.

    Args:
        spike_time_ms: Center of the one spike in the sweep.
        has_baseline: Whether the baseline is free of spikes.
        has_ratio: Whether the baseline and the step are both free of spikes.
    """
    time = _make_time(400.0)
    voltage = _sag_voltage(time, -65.0, -90.0, -75.0, 50.0, 250.0)
    spikes = analyze_aps(
        time, _add_spike(np.full_like(time, -65.0), time, spike_time_ms)
    )
    point = compute_sag_point(time, voltage, spikes, -5.0, 50.0, 250.0)
    assert len(spikes.spikes) == 1
    assert (point.baseline_voltage is not None) is has_baseline
    assert (point.sag_ratio is not None) is has_ratio


@pytest.mark.parametrize(
    ("spike_time_ms", "min_quiet_ms", "has_ratio"),
    [
        (80.0, 50.0, True),
        (110.0, 50.0, False),
        (110.0, 30.0, True),
        (145.0, 0.0, False),
    ],
    ids=["long before", "recent", "recent but allowed", "in the baseline"],
)
def test_a_spike_before_the_step_needs_a_quiet_period_after_it(
    spike_time_ms: float, min_quiet_ms: float, has_ratio: bool
) -> None:
    """A spike only removes the ratio when it is too close to the step.

    The step starts at 150 ms, and the baseline leaves the early spike out.

    Args:
        spike_time_ms: Center of the one spike in the sweep.
        min_quiet_ms: Time without spikes required before the step.
        has_ratio: Whether the step then has a baseline and a ratio.
    """
    time = _make_time(500.0)
    voltage = _sag_voltage(time, -65.0, -90.0, -75.0, 150.0, 350.0, tau_ms=5.0)
    voltage = _add_spike(voltage, time, spike_time_ms)
    point = compute_sag_point(
        time,
        voltage,
        analyze_aps(time, voltage),
        -5.0,
        150.0,
        350.0,
        min_quiet_ms=min_quiet_ms,
    )
    assert point.pre_stimulus_spike_count == 1
    if has_ratio:
        assert point.baseline_voltage == pytest.approx(-65.0, abs=1e-6)
        assert point.sag_ratio == pytest.approx(0.6, abs=1e-6)
    else:
        assert point.baseline_voltage is None
        assert point.sag_ratio is None


def test_a_spike_starting_before_the_step_gives_no_ratio() -> None:
    """A spike whose upstroke starts before the step disturbs the baseline.

    The upstroke starts at 148 ms, slows, and reaches its threshold at 150.5 ms,
    just after the step begins at 150 ms.
    """
    time = _make_time(500.0)
    voltage = np.interp(
        time,
        [148.0, 148.2, 150.5, 151.0, 152.0, 350.0, 352.0],
        [-65.0, -55.0, -45.0, 30.0, -90.0, -90.0, -65.0],
    )
    spikes = analyze_aps(time, voltage)
    assert spikes.spikes[0].threshold_time > 150.0

    point = compute_sag_point(time, voltage, spikes, -5.0, 150.0, 350.0)

    assert point.pre_stimulus_spike_count == 1
    assert point.sag_ratio is None


def test_baseline_is_the_voltage_just_before_the_step() -> None:
    """A drift before the step does not pull the baseline from its end value."""
    time = _make_time(300.0)
    voltage = _sag_voltage(time, -65.0, -90.0, -75.0, 50.0, 250.0)
    voltage[time < 40.0] = -70.0
    assert _sag_point_of(time, voltage).baseline_voltage == pytest.approx(-65.0)


@pytest.mark.parametrize(
    ("v_rest", "v_step"), [(-65.0, -65.0), (-70.03, -70.03), (-65.0, -60.0)]
)
def test_no_hyperpolarizing_deflection_gives_no_ratio(
    v_rest: float, v_step: float
) -> None:
    """A flat or depolarized step has a baseline but no ratio.

    The mean of the -70.03 mV baseline lies above its samples by rounding
    error, which does not count as a deflection.

    Args:
        v_rest: Voltage outside the step (mV).
        v_step: Voltage during the step (mV).
    """
    time = _make_time(300.0)
    point = _sag_point_of(time, _flat_step_voltage(time, v_rest, v_step, 50.0, 250.0))
    assert point.baseline_voltage == pytest.approx(v_rest)
    assert point.sag_ratio is None


# ---------------------------------------------------------------------------
# analyze_hyperpolarization
# ---------------------------------------------------------------------------


def _hyp_protocol(
    min_stimulus: float = -9.0, max_stimulus: float = -3.0, stimulus_step: float = 3.0
) -> ClampProtocol:
    """Build a current-step family with a step from 50 to 250 ms.

    Args:
        min_stimulus: Step amplitude of the first sweep (µA/cm²).
        max_stimulus: Step amplitude of the last sweep (µA/cm²).
        stimulus_step: Spacing between amplitudes (µA/cm²).

    Returns:
        The protocol, 350 ms long.
    """
    return build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=50.0,
        stimulus_duration=200.0,
        post_stimulus_duration=100.0,
        min_stimulus=min_stimulus,
        max_stimulus=max_stimulus,
        stimulus_step=stimulus_step,
    )


def _sag_voltages(protocol: ClampProtocol) -> list[np.ndarray]:
    """Build a sagging trace for each sweep, deeper for stronger steps.

    Args:
        protocol: A current-step protocol with its step from 50 to 250 ms.

    Returns:
        One voltage trace per sweep, sampled at ``protocol.time_ms``.
    """
    time = protocol.time_ms
    return [
        _sag_voltage(time, -65.0, -65.0 + 3.0 * level, -65.0 + 2.0 * level, 50.0, 250.0)
        for level in protocol.step_levels
        if level is not None
    ]


def test_analyze_hyperpolarization_matches_each_sweep(hh_model: Neuron) -> None:
    """Each point is the sweep's sag point at the protocol's step and window."""
    protocol = _hyp_protocol()
    voltages = _sag_voltages(protocol)
    run = run_with_spikes(hh_model, protocol, voltages=voltages)

    result = analyze_hyperpolarization(run)

    time = protocol.time_ms
    expected = [
        compute_sag_point(time, v, analyze_aps(time, v), level, 50.0, 250.0)
        for v, level in zip(voltages, [-9.0, -6.0, -3.0])
    ]
    assert result.points == expected
    assert result.current_steps == pytest.approx([-9.0, -6.0, -3.0])
    assert result.sag_amplitudes[0] > result.sag_amplitudes[-1] > 0.0


def test_sag_ratios_lists_each_step(hh_model: Neuron) -> None:
    """The ratios follow the steps, with None for a sweep that has no ratio."""
    protocol = _hyp_protocol()
    run = run_with_spikes(
        hh_model, protocol, [[], [20.0], []], voltages=_sag_voltages(protocol)
    )
    ratios = analyze_hyperpolarization(run).sag_ratios
    assert ratios[1] is None
    # Each trace relaxes from 3 to 2 mV per µA/cm² below its baseline.
    assert [ratios[0], ratios[2]] == pytest.approx([1 / 3, 1 / 3], abs=0.01)


def test_analyze_hyperpolarization_skips_non_negative_steps(
    hh_model: Neuron,
) -> None:
    """Sweeps with a zero or positive step are left out."""
    run = run_with_spikes(hh_model, _hyp_protocol(-5.0, 5.0, 5.0))
    result = analyze_hyperpolarization(run)
    assert result.current_steps == pytest.approx([-5.0])


def test_analyze_hyperpolarization_needs_a_negative_step(
    hh_model: Neuron,
) -> None:
    """A family with no negative step raises."""
    run = run_with_spikes(hh_model, _hyp_protocol(0.0, 4.0, 2.0))
    with pytest.raises(ValueError, match="negative step"):
        analyze_hyperpolarization(run)


def test_analyze_hyperpolarization_rejects_a_single_sweep(
    hh_model: Neuron,
) -> None:
    """A run of one step is not a family."""
    run = run_with_spikes(hh_model, _hyp_protocol(-5.0, -5.0, 0.0))
    with pytest.raises(ValueError, match="at least 2 sweeps"):
        analyze_hyperpolarization(run)


def test_analyze_hyperpolarization_passes_the_rebound_window(
    hh_model: Neuron,
) -> None:
    """A spike 30 ms after the step is a rebound spike only in a long enough window."""
    run = run_with_spikes(hh_model, _hyp_protocol(), [[280.0], [], []])
    assert analyze_hyperpolarization(run).points[0].rebound_spike_count == 1
    short = analyze_hyperpolarization(run, rebound_window_ms=10.0)
    assert short.points[0].rebound_spike_count == 0


def test_analyze_hyperpolarization_passes_the_quiet_period(hh_model: Neuron) -> None:
    """A spike 25 ms before the step allows a ratio only with a shorter period."""
    protocol = _hyp_protocol()
    run = run_with_spikes(
        hh_model, protocol, [[25.0], [], []], voltages=_sag_voltages(protocol)
    )
    assert analyze_hyperpolarization(run).sag_ratios[0] is None
    assert analyze_hyperpolarization(run, min_quiet_ms=20.0).sag_ratios[0] is not None


def test_analyze_hyperpolarization_reuses_the_given_spike_analysis(
    hh_model: Neuron,
) -> None:
    """Spikes come from ap_results, not from the run's traces, when it is given."""
    protocol = _hyp_protocol()
    flat = run_with_spikes(hh_model, protocol)
    spiking = run_with_spikes(hh_model, protocol, [[20.0], [260.0, 280.0], []])
    result = analyze_hyperpolarization(flat, ap_results=analyze_run_aps(spiking))
    assert result.rebound_spike_counts == [0, 2, 0]
    assert [p.pre_stimulus_spike_count for p in result.points] == [1, 0, 0]
    assert result.fires_spontaneously is True


def _sag_point(current_step: float, pre_stimulus_spike_count: int) -> SagPoint:
    """Build a SagPoint with fixed voltages and a chosen pre-stimulus count.

    Args:
        current_step: Injected current amplitude (µA/cm²).
        pre_stimulus_spike_count: Spikes before the step.

    Returns:
        The point.
    """
    return SagPoint(
        current_step=current_step,
        baseline_voltage=None if pre_stimulus_spike_count else -70.0,
        peak_voltage=-80.0,
        steady_state_voltage=-78.0,
        sag_amplitude=2.0,
        sag_ratio=None if pre_stimulus_spike_count else 0.2,
        rebound_spike_count=0,
        pre_stimulus_spike_count=pre_stimulus_spike_count,
    )


def test_fires_spontaneously_when_any_sweep_fires_before_its_step() -> None:
    """One sweep with a spike before its step marks the neuron as spontaneous."""
    result = HyperpolarizationAnalysisResult(
        points=[_sag_point(-4.0, 0), _sag_point(-2.0, 1)]
    )
    assert result.fires_spontaneously is True


def test_does_not_fire_spontaneously_without_early_spikes() -> None:
    """With no spikes before any step the neuron is not spontaneous."""
    result = HyperpolarizationAnalysisResult(
        points=[_sag_point(-4.0, 0), _sag_point(-2.0, 0)]
    )
    assert result.fires_spontaneously is False
