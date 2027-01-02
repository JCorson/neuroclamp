"""Unit tests for the neuroclamp.analysis.ap_metrics module.

Verifies spike detection and per-spike metric extraction using synthetic traces:
no spikes, single spike, parameter sensitivity. Tests that drive a real HH
simulation live in tests/integration/test_ap_metrics_simulation.py.
"""

import numpy as np
import pytest

from neuroclamp.analysis.ap_metrics import (
    APAnalysisResult,
    analyze_aps,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = 0.025  # ms, matches SIM_SAMPLING_FREQ = 40 kHz


def _make_time(duration_ms: float) -> np.ndarray:
    """Create a time array from 0 to duration_ms with dt = 0.025 ms.

    Args:
        duration_ms: Duration of the trace in ms.

    Returns:
        1-D float array of time points.
    """
    return np.arange(0.0, duration_ms, _DT)


def _flat_trace(
    duration_ms: float = 100.0, v: float = -65.0
) -> tuple[np.ndarray, np.ndarray]:
    """Create a flat voltage trace at a constant voltage.

    Args:
        duration_ms: Duration of the trace in ms.
        v: Voltage level in mV.

    Returns:
        Tuple of (time, voltage) arrays.
    """
    t = _make_time(duration_ms)
    return t, np.full_like(t, v)


def _triangular_spike(
    baseline: float = -65.0,
    peak: float = 40.0,
    onset_ms: float = 10.0,
    rise_ms: float = 0.5,
    fall_ms: float = 0.5,
    total_ms: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a voltage trace containing one perfectly triangular spike.

    The spike rises linearly from ``baseline`` to ``peak`` in ``rise_ms`` ms,
    then falls linearly back to ``baseline`` in ``fall_ms`` ms.

    Args:
        baseline: Resting voltage in mV.
        peak: Peak voltage of the spike in mV.
        onset_ms: Time of spike onset (threshold crossing) in ms.
        rise_ms: Duration of the rising phase in ms.
        fall_ms: Duration of the falling phase in ms.
        total_ms: Total trace duration in ms.

    Returns:
        Tuple of (time, voltage) arrays.
    """
    t = _make_time(total_ms)
    v = np.full_like(t, baseline)
    rise_end = onset_ms + rise_ms
    fall_end = rise_end + fall_ms
    # Rising phase
    mask_rise = (t >= onset_ms) & (t < rise_end)
    v[mask_rise] = baseline + (peak - baseline) * (t[mask_rise] - onset_ms) / rise_ms
    # Peak sample
    mask_peak = t == rise_end
    v[mask_peak] = peak
    # Falling phase
    mask_fall = (t > rise_end) & (t <= fall_end)
    v[mask_fall] = peak - (peak - baseline) * (t[mask_fall] - rise_end) / fall_ms
    return t, v


# ---------------------------------------------------------------------------
# No spikes
# ---------------------------------------------------------------------------


def test_no_spikes_flat_trace():
    """analyze_aps returns zero spikes for a flat trace at resting potential."""
    t, v = _flat_trace()
    result = analyze_aps(t, v)

    assert isinstance(result, APAnalysisResult)
    assert result.spike_count == 0
    assert result.spikes == []
    assert result.isis == []
    assert result.mean_threshold_voltage is None
    assert result.mean_peak_voltage is None
    assert result.mean_rise_time is None
    assert result.mean_half_width is None
    assert result.mean_ahp_depth is None
    assert result.mean_isi is None
    assert result.firing_rate is None


def test_no_spikes_subthreshold_oscillation():
    """analyze_aps rejects events that never reach min_spike_height."""
    t = _make_time(50.0)
    # Oscillation that peaks at -30 mV — below default min_spike_height of -20 mV
    v = -50.0 + 20.0 * np.sin(2 * np.pi * 0.1 * t)  # peak ≈ -30 mV
    result = analyze_aps(t, v, min_spike_height=-20.0)

    assert result.spike_count == 0


def test_empty_trace():
    """analyze_aps handles a trace with fewer than 2 samples gracefully."""
    result = analyze_aps(np.array([0.0]), np.array([-65.0]))
    assert result.spike_count == 0


# ---------------------------------------------------------------------------
# Single spike
# ---------------------------------------------------------------------------


def test_single_spike_detection():
    """analyze_aps detects exactly one spike in a trace with one AP."""
    t, v = _triangular_spike()
    result = analyze_aps(t, v)

    assert result.spike_count == 1
    assert len(result.spikes) == 1
    assert result.isis == []
    assert result.mean_isi is None
    assert result.firing_rate is None


def test_single_spike_peak_voltage():
    """Peak voltage is extracted near the true spike apex."""
    t, v = _triangular_spike(peak=40.0)
    result = analyze_aps(t, v)

    assert result.spikes[0].peak_voltage == pytest.approx(40.0, abs=1.0)
    assert result.mean_peak_voltage == pytest.approx(40.0, abs=1.0)


def test_single_spike_rise_time():
    """Rise time is approximately equal to the constructed rise duration."""
    rise_ms = 0.5
    t, v = _triangular_spike(rise_ms=rise_ms)
    result = analyze_aps(t, v)

    # Allow ±2 samples of tolerance (~0.05 ms)
    assert result.spikes[0].rise_time == pytest.approx(rise_ms, abs=0.05)
    assert result.mean_rise_time == pytest.approx(rise_ms, abs=0.05)


def test_single_spike_ahp_depth():
    """AHP depth equals the post-spike minimum (baseline) for a single spike."""
    baseline = -65.0
    t, v = _triangular_spike(baseline=baseline)
    result = analyze_aps(t, v)

    # After the spike the trace returns to baseline
    assert result.spikes[0].ahp_depth == pytest.approx(baseline, abs=1.0)
    assert result.mean_ahp_depth == pytest.approx(baseline, abs=1.0)


def test_single_spike_half_width_geometry():
    """Half-width of a symmetric triangular spike equals half the total spike duration.

    For a symmetric triangle (rise_ms == fall_ms), the half-amplitude level
    bisects each slope at the midpoint, so the half-width should be half the
    total (rise + fall) duration.
    """
    rise_ms = 0.5
    fall_ms = 0.5
    t, v = _triangular_spike(rise_ms=rise_ms, fall_ms=fall_ms)
    result = analyze_aps(t, v)

    expected_hw = (rise_ms + fall_ms) / 2.0
    assert result.spikes[0].half_width == pytest.approx(expected_hw, abs=0.06)
    assert result.mean_half_width == pytest.approx(expected_hw, abs=0.06)


# ---------------------------------------------------------------------------
# Parameter sensitivity
# ---------------------------------------------------------------------------


def test_min_spike_height_filters_events():
    """Events below min_spike_height are excluded from results."""
    t, v = _triangular_spike(peak=5.0)  # peak at +5 mV

    # With default min_spike_height=-20 mV the +5 mV peak passes
    result_permissive = analyze_aps(t, v, min_spike_height=-20.0)
    # With min_spike_height=10 mV the +5 mV peak is rejected
    result_strict = analyze_aps(t, v, min_spike_height=10.0)

    assert result_permissive.spike_count == 1
    assert result_strict.spike_count == 0


# ---------------------------------------------------------------------------
# Separating spikes and placing the threshold
# ---------------------------------------------------------------------------


def _piecewise_trace(
    points: list[tuple[float, float]], dt: float = _DT
) -> tuple[np.ndarray, np.ndarray]:
    """Create a voltage trace of straight lines between given points.

    Args:
        points: ``(time, voltage)`` corners in ms and mV, in time order and
            starting at 0 ms.
        dt: Sample interval in ms.

    Returns:
        Tuple of (time, voltage) arrays.
    """
    corner_times, corner_voltages = zip(*points)
    t = np.arange(round(corner_times[-1] / dt) + 1) * dt
    return t, np.interp(t, corner_times, corner_voltages)


@pytest.mark.parametrize("sampling_khz", [10, 20, 40, 100])
def test_spikes_less_than_1_ms_apart_are_separate(sampling_khz: int):
    """An upstroke 0.5 ms after the previous peak is a new spike at any rate."""
    t, v = _piecewise_trace(
        [(0, -65), (5, -65), (5.5, 30), (6, -65), (6.5, 30), (7, -65), (10, -65)],
        dt=1.0 / sampling_khz,
    )

    result = analyze_aps(t, v)

    assert result.spike_count == 2
    assert result.isis == pytest.approx([1.0])


@pytest.mark.parametrize(("dip", "expected"), [(-10.0, 1), (-20.0, 1), (-30.0, 2)])
def test_dip_between_peaks_separates_spikes_below_min_height(dip: float, expected: int):
    """Two peaks are two spikes only if the voltage dips below min_spike_height."""
    t, v = _piecewise_trace(
        [(0, -65), (5, -65), (5.5, 30), (7, dip), (7.5, 30), (8.5, -65), (12, -65)]
    )

    assert analyze_aps(t, v, min_spike_height=-20.0).spike_count == expected


def test_slowing_within_an_upstroke_is_one_spike():
    """An upstroke that slows below the dV/dt threshold and resumes is one spike."""
    t, v = _piecewise_trace(
        [(0, -65), (5, -65), (5.2, -15), (5.7, -10), (6, 30), (6.5, -65), (10, -65)]
    )

    assert analyze_aps(t, v).spike_count == 1


def test_threshold_is_at_the_upstroke_after_a_step_edge():
    """A fast jump at the edge of a current step is not taken as the threshold."""
    t, v = _piecewise_trace(
        [(0, -65), (5, -65), (5.2, -55), (7, -45), (7.5, 30), (8, -65), (12, -65)]
    )

    spike = analyze_aps(t, v).spikes[0]

    assert spike.threshold_voltage == pytest.approx(-45.0, abs=0.5)
    assert spike.rise_time == pytest.approx(0.5, abs=0.05)
    assert spike.upstroke_start_time == pytest.approx(5.0, abs=0.05)


def test_threshold_is_at_the_upstroke_after_an_ahp_rebound():
    """A fast rebound from the previous AHP is not taken as the threshold."""
    t, v = _piecewise_trace(
        [
            *[(0, -65), (5, -45), (5.5, 30), (6, -75)],
            *[(6.5, -60), (8, -45), (8.5, 30), (9, -65), (12, -65)],
        ]
    )

    result = analyze_aps(t, v)

    assert result.spike_count == 2
    assert result.spikes[1].threshold_voltage == pytest.approx(-45.0, abs=0.5)
    assert result.spikes[0].ahp_depth == pytest.approx(-75.0, abs=0.5)


def _charging_trace(rate: float, dt: float = _DT) -> tuple[np.ndarray, np.ndarray]:
    """Build a spike whose upstroke follows passive charging at a given rate.

    A step edge at 5 ms takes the voltage from -65 to -53 mV at 40 mV/ms, the
    current then charges it to -45 mV, and the upstroke rises at 150 mV/ms.

    Args:
        rate: dV/dt of the charging from -53 to -45 mV (mV/ms).
        dt: Sample interval in ms.

    Returns:
        Tuple of (time, voltage) arrays.
    """
    onset = 5.3 + 8.0 / rate
    return _piecewise_trace(
        [
            *[(0, -65), (5, -65), (5.3, -53), (onset, -45)],
            *[(onset + 0.5, 30), (onset + 1, -65), (onset + 5, -65)],
        ],
        dt=dt,
    )


@pytest.mark.parametrize("rate", [15, 18, 19, 20, 21, 22, 25, 30])
def test_threshold_does_not_depend_on_the_charging_rate(rate: float):
    """The onset is found whether charging is slower or faster than 20 mV/ms."""
    t, v = _charging_trace(rate)

    spike = analyze_aps(t, v).spikes[0]

    assert spike.threshold_voltage == pytest.approx(-45.0, abs=1.0)
    assert spike.rise_time == pytest.approx(0.5, abs=0.05)
    assert spike.upstroke_start_time == pytest.approx(5.0, abs=0.05)


@pytest.mark.parametrize("rate", [16, 19, 21, 25])
def test_threshold_of_a_slow_upstroke_is_not_at_the_step_edge(rate: float):
    """Charging is recognized when the upstroke is only a few times steeper."""
    onset = 5.25 + 10.0 / rate
    t, v = _piecewise_trace(
        [
            *[(0, -65), (5, -65), (5.25, -55), (onset, -45)],
            *[(onset + 1, 15), (onset + 2, -65), (onset + 6, -65)],
        ]
    )

    spike = analyze_aps(t, v).spikes[0]

    assert spike.threshold_voltage == pytest.approx(-45.0, abs=1.0)


@pytest.mark.parametrize("dt", [0.1, 0.05, 0.01])
def test_threshold_after_fast_charging_at_other_sample_intervals(dt: float):
    """The onset after fast charging is found to within one sample."""
    t, v = _charging_trace(25.0, dt=dt)

    spike = analyze_aps(t, v).spikes[0]

    assert spike.rise_time == pytest.approx(0.5, abs=1.5 * dt)


def test_threshold_of_a_briefly_interrupted_upstroke_is_at_its_start():
    """A slowing just after the onset does not move the threshold up to it."""
    t, v = _piecewise_trace(
        [
            *[(0, -65), (5, -40), (5.1, -37), (5.2, -36)],
            *[(5.7, 30), (6.2, -65), (10, -65)],
        ]
    )

    spike = analyze_aps(t, v).spikes[0]

    assert spike.threshold_voltage == pytest.approx(-40.0, abs=0.5)


def test_threshold_of_a_steadily_accelerating_upstroke_is_the_dvdt_crossing():
    """Without passive charging the threshold is where dV/dt reaches its limit.

    The voltage above -65 mV grows exponentially at 4 per ms, so dV/dt is
    20 mV/ms where the voltage is 5 mV above it, and 40 mV/ms at 10 mV.
    """
    t = np.arange(400) * _DT
    rise = -65.0 + 0.01 * np.exp(4.0 * t)
    peak = int(np.argmax(rise >= 30.0))
    v = np.concatenate([rise[:peak], np.linspace(30.0, -65.0, 40)])
    t = np.arange(len(v)) * _DT

    default = analyze_aps(t, v).spikes[0]
    raised = analyze_aps(t, v, dvdt_threshold=40.0).spikes[0]

    assert default.threshold_voltage == pytest.approx(-60.0, abs=0.6)
    assert raised.threshold_voltage == pytest.approx(-55.0, abs=1.2)
    assert default.threshold_time == default.upstroke_start_time


def test_threshold_is_at_the_upstroke_after_charging_that_speeds_up_slightly():
    """Charging whose dV/dt rises by about 1% over 6 mV is still charging.

    The voltage charges from -65 to -45 mV at 30 mV/ms and slightly faster, then
    rises at 150 mV/ms.
    """
    charging = -65.0 + np.cumsum(np.full(27, 30.0 * _DT) * 1.0015 ** np.arange(27))
    upstroke = np.arange(charging[-1], 30.0, 150.0 * _DT)[1:]
    fall = np.linspace(upstroke[-1], -65.0, 20)[1:]
    v = np.concatenate(
        [np.full(200, -65.0), charging, upstroke, fall, np.full(100, -65.0)]
    )
    t = np.arange(len(v)) * _DT

    spike = analyze_aps(t, v).spikes[0]

    assert spike.threshold_voltage == pytest.approx(charging[-1], abs=1.0)
    assert spike.upstroke_start_time == pytest.approx(5.0, abs=0.05)


def test_threshold_when_the_upstroke_is_steepest_at_its_first_sample():
    """The onset is the corner when dV/dt jumps there and then only declines.

    At 1 MHz, dozens of charging samples lie within 1 mV of the corner, so dV/dt
    averaged around it stays close to the charging rate.
    """
    dt = 0.001
    steps = np.concatenate([np.full(667, 30.0), np.linspace(80.0, 60.0, 1100)]) * dt
    rise = -65.0 + np.concatenate([[0.0], np.cumsum(steps)])
    fall = np.linspace(rise[-1], -65.0, 1000)[1:]
    v = np.concatenate([np.full(100, -65.0), rise, fall, np.full(100, -65.0)])

    spike = analyze_aps(np.arange(len(v)) * dt, v).spikes[0]

    assert spike.threshold_voltage == pytest.approx(rise[667], abs=0.1)


def test_threshold_of_a_steadily_accelerating_upstroke_tolerates_noise():
    """Noise does not move the onset of an upstroke that follows no charging.

    dV/dt is 2 mV/ms per mV above -60 mV, so it reaches 20 mV/ms at -50 mV.
    """
    rise = -60.0 + 0.5 * np.exp(2.0 * np.arange(0.0, 2.6, _DT))
    fall = np.linspace(rise[-1], -65.0, 40)[1:]
    v = np.concatenate([rise, fall, np.full(100, -65.0)])
    t = np.arange(len(v)) * _DT

    errors = []
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0.0, 0.05, len(v))
        errors.append(analyze_aps(t, v + noise).spikes[0].threshold_voltage + 50.0)

    assert np.abs(np.median(errors)) < 1.0
    assert np.abs(errors).max() < 2.5


def test_flat_trace_with_a_zero_dvdt_threshold_has_a_measurable_spike():
    """A crossing where the voltage is flat before it falls is still measured."""
    t = np.arange(4) * _DT
    v = np.array([0.0, 0.0, -30.0, -60.0])

    assert analyze_aps(t, v, dvdt_threshold=0.0).spike_count == 1
