"""Unit tests for neuroclamp.analysis.fi_curve.

Covers compute_fi_point, analyze_fi, estimate_rheobase and estimate_fi_slope
with synthetic voltage traces, hand-built runs and edge cases.
Integration tests against real HH simulations live in
tests/integration/test_fi_curve_simulation.py.
"""

import numpy as np
import pytest

from neuroclamp import (
    ClampProtocol,
    Neuron,
    analyze_run_aps,
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp.analysis.ap_metrics import analyze_aps
from neuroclamp.analysis.fi_curve import (
    FIAnalysisResult,
    FIPoint,
    RheobaseEstimate,
    analyze_fi,
    compute_fi_point,
    estimate_fi_slope,
    estimate_rheobase,
)
from neuroclamp.constants import RAMP_PROTOCOL, STEP_PROTOCOL
from tests._runs import run_with_spikes

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = 0.025  # ms — matches SIM_SAMPLING_FREQ = 40 kHz


def _make_time(duration_ms: float) -> np.ndarray:
    """Create a time array from 0 to duration_ms with dt = 0.025 ms.

    Args:
        duration_ms: Total duration in ms.

    Returns:
        1-D float array of time points in ms.
    """
    return np.arange(0.0, duration_ms, _DT)


def _make_spike_voltage(
    time: np.ndarray,
    spike_times_ms: list[float],
    baseline: float = -65.0,
    spike_height: float = 80.0,
    spike_width_ms: float = 1.0,
) -> np.ndarray:
    """Create a synthetic voltage trace with rectangular spikes.

    Outside spike windows the voltage is held at ``baseline``.  Each spike is
    a rectangular bump from ``baseline`` to ``baseline + spike_height`` lasting
    ``spike_width_ms``.  The default ``spike_height`` of 80 mV places the peak
    at 15 mV, comfortably above the ``analyze_aps`` rejection threshold of
    -20 mV.

    Args:
        time: Time axis in ms.
        spike_times_ms: Peak times for each spike in ms.
        baseline: Resting membrane potential in mV.
        spike_height: Height of each rectangular spike above baseline in mV.
        spike_width_ms: Duration of each rectangular spike in ms.

    Returns:
        1-D voltage array in mV.
    """
    voltage = np.full_like(time, baseline)
    for t_peak in spike_times_ms:
        mask = (time >= t_peak - spike_width_ms / 2) & (
            time < t_peak + spike_width_ms / 2
        )
        voltage[mask] = baseline + spike_height
    return voltage


def _make_fi_result(
    spike_counts: list[int],
    current_steps: list[float],
    pre_stimulus_spike_counts: list[int] | None = None,
) -> FIAnalysisResult:
    """Build a synthetic FIAnalysisResult with given spike counts and current steps.

    Firing rate fields are left as None throughout — they are not needed for
    rheobase estimation.

    Args:
        spike_counts: Number of spikes for each point, parallel to current_steps.
        current_steps: Injected current amplitude for each point (µA/cm²).
        pre_stimulus_spike_counts: Spikes before the stimulus for each point;
            zero for every point when ``None``.

    Returns:
        An :class:`FIAnalysisResult` with one :class:`FIPoint` per entry.
    """
    if pre_stimulus_spike_counts is None:
        pre_stimulus_spike_counts = [0] * len(spike_counts)
    points = [
        FIPoint(
            current_step=step,
            spike_count=count,
            pre_stimulus_spike_count=early,
            mean_firing_rate=None,
            initial_firing_rate=None,
            steady_state_firing_rate=None,
            fires_throughout=False,
        )
        for step, count, early in zip(
            current_steps, spike_counts, pre_stimulus_spike_counts
        )
    ]
    return FIAnalysisResult(points=points)


# ---------------------------------------------------------------------------
# compute_fi_point — basic attributes
# ---------------------------------------------------------------------------


def test_compute_fi_point_returns_fipoint_instance():
    """compute_fi_point returns an FIPoint dataclass instance."""
    time = _make_time(50.0)
    voltage = np.full_like(time, -65.0)
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 40.0)
    assert isinstance(point, FIPoint)


def test_compute_fi_point_current_step_stored():
    """The supplied current_step is stored on the returned FIPoint."""
    time = _make_time(30.0)
    voltage = np.full_like(time, -65.0)
    point = compute_fi_point(analyze_aps(time, voltage), 12.5, 5.0, 25.0)
    assert point.current_step == pytest.approx(12.5)


# ---------------------------------------------------------------------------
# compute_fi_point — whether firing lasts throughout the step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spike_times", "expected"),
    [
        ([20.0, 40.0, 60.0, 80.0, 100.0], True),
        ([12.0, 15.0], False),  # a burst at onset, then silence
        ([30.0, 50.0, 71.0], True),  # 39 ms of silence, longest interval 21 ms
        ([30.0, 50.0, 69.0], False),  # 41 ms of silence, longest interval 20 ms
        ([100.0], False),
        ([], False),
    ],
)
def test_compute_fi_point_fires_throughout(
    spike_times: list[float], expected: bool
) -> None:
    """Firing lasts when the final silence is within twice the longest interval.

    Args:
        spike_times: Peak times of the spikes in a step from 10 to 110 ms.
        expected: Whether firing counts as lasting throughout the step.
    """
    time = _make_time(130.0)
    voltage = _make_spike_voltage(time, spike_times)
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 110.0)
    assert point.spike_count == len(spike_times)
    assert point.fires_throughout is expected


# ---------------------------------------------------------------------------
# compute_fi_point — no spikes
# ---------------------------------------------------------------------------


def test_compute_fi_point_no_spikes_zero_count():
    """A silent trace produces spike_count of 0."""
    time = _make_time(50.0)
    voltage = np.full_like(time, -65.0)
    point = compute_fi_point(analyze_aps(time, voltage), 0.0, 10.0, 40.0)
    assert point.spike_count == 0


def test_compute_fi_point_no_spikes_rates_none():
    """A silent trace has all firing rate fields set to None."""
    time = _make_time(50.0)
    voltage = np.full_like(time, -65.0)
    point = compute_fi_point(analyze_aps(time, voltage), 0.0, 10.0, 40.0)
    assert point.mean_firing_rate is None
    assert point.initial_firing_rate is None
    assert point.steady_state_firing_rate is None


# ---------------------------------------------------------------------------
# compute_fi_point — single spike
# ---------------------------------------------------------------------------


def test_compute_fi_point_single_spike_count():
    """A trace with one in-window spike produces spike_count of 1."""
    time = _make_time(50.0)
    voltage = _make_spike_voltage(time, [20.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 40.0)
    assert point.spike_count == 1


def test_compute_fi_point_single_spike_rates_none():
    """A single in-window spike produces all firing rate fields as None."""
    time = _make_time(50.0)
    voltage = _make_spike_voltage(time, [20.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 40.0)
    assert point.mean_firing_rate is None
    assert point.initial_firing_rate is None
    assert point.steady_state_firing_rate is None


# ---------------------------------------------------------------------------
# compute_fi_point — two spikes (initial == steady-state)
# ---------------------------------------------------------------------------


def test_compute_fi_point_two_spikes_count():
    """A trace with two in-window spikes produces spike_count of 2."""
    time = _make_time(100.0)
    voltage = _make_spike_voltage(time, [20.0, 40.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 80.0)
    assert point.spike_count == 2


def test_compute_fi_point_two_spikes_mean_rate():
    """Mean firing rate for two spikes equals 1000 / ISI."""
    time = _make_time(100.0)
    # Peaks at 20 ms and 40 ms → ISI = 20 ms → rate = 50 Hz
    voltage = _make_spike_voltage(time, [20.0, 40.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 80.0)
    assert point.mean_firing_rate == pytest.approx(50.0, rel=0.05)


def test_compute_fi_point_two_spikes_initial_equals_steady():
    """With two spikes there is one ISI so initial and steady-state rates are equal."""
    time = _make_time(100.0)
    voltage = _make_spike_voltage(time, [20.0, 40.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 80.0)
    assert point.initial_firing_rate == pytest.approx(point.steady_state_firing_rate)


# ---------------------------------------------------------------------------
# compute_fi_point — three spikes (distinct initial and steady-state)
# ---------------------------------------------------------------------------


def test_compute_fi_point_three_spikes_initial_from_first_isi():
    """Initial firing rate is derived from the first ISI."""
    time = _make_time(150.0)
    # Peaks at 20, 30, 60 ms → ISIs = [10, 30] ms
    # Initial rate = 1000/10 = 100 Hz
    voltage = _make_spike_voltage(time, [20.0, 30.0, 60.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 120.0)
    assert point.initial_firing_rate == pytest.approx(100.0, rel=0.05)


def test_compute_fi_point_three_spikes_steady_from_last_isi():
    """Steady-state firing rate is derived from the last ISI."""
    time = _make_time(150.0)
    # ISIs = [10, 30] ms → steady-state rate = 1000/30 ≈ 33.3 Hz
    voltage = _make_spike_voltage(time, [20.0, 30.0, 60.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 120.0)
    assert point.steady_state_firing_rate == pytest.approx(1000.0 / 30.0, rel=0.05)


# ---------------------------------------------------------------------------
# compute_fi_point — window filtering
# ---------------------------------------------------------------------------


def test_compute_fi_point_spike_outside_window_excluded():
    """Spikes whose threshold time falls outside the stimulus window are excluded."""
    time = _make_time(100.0)
    # Spike at 5 ms is before stim_start=10; spike at 50 ms is inside window
    voltage = _make_spike_voltage(time, [5.0, 50.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 80.0)
    # Only the in-window spike at 50 ms counts
    assert point.spike_count == 1


def test_compute_fi_point_counts_spikes_before_the_window():
    """Spikes that cross threshold before the window are counted as pre-stimulus."""
    time = _make_time(100.0)
    voltage = _make_spike_voltage(time, [3.0, 7.0, 50.0, 90.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 80.0)
    assert point.pre_stimulus_spike_count == 2
    assert point.spike_count == 1


def test_compute_fi_point_spike_at_window_start_is_in_window():
    """A spike crossing threshold exactly at the window start is evoked, not early."""
    time = _make_time(100.0)
    ap_result = analyze_aps(time, _make_spike_voltage(time, [30.0]))
    upstroke_start = ap_result.spikes[0].upstroke_start_time
    point = compute_fi_point(ap_result, 5.0, upstroke_start, 80.0)
    assert point.pre_stimulus_spike_count == 0
    assert point.spike_count == 1


def test_compute_fi_point_without_early_spikes_has_zero_pre_stimulus_count():
    """A sweep that fires only during the window has no pre-stimulus spikes."""
    time = _make_time(100.0)
    voltage = _make_spike_voltage(time, [30.0, 60.0])
    point = compute_fi_point(analyze_aps(time, voltage), 5.0, 10.0, 80.0)
    assert point.pre_stimulus_spike_count == 0


# ---------------------------------------------------------------------------
# analyze_fi
# ---------------------------------------------------------------------------


def _step_protocol(
    min_stimulus: float = 0.0,
    max_stimulus: float = 10.0,
    stimulus_step: float = 5.0,
    stimulus_duration: float = 50.0,
) -> ClampProtocol:
    """Build a current-step family with a stimulus from 10 ms.

    Args:
        min_stimulus: Step amplitude of the first sweep (µA/cm²).
        max_stimulus: Step amplitude of the last sweep (µA/cm²).
        stimulus_step: Spacing between amplitudes (µA/cm²).
        stimulus_duration: Duration of the step (ms).

    Returns:
        The protocol, with 10 ms before the step and 10 ms after it.
    """
    return build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=stimulus_duration,
        post_stimulus_duration=10.0,
        min_stimulus=min_stimulus,
        max_stimulus=max_stimulus,
        stimulus_step=stimulus_step,
    )


def test_analyze_fi_scores_each_sweep_at_its_step(hh_model: Neuron) -> None:
    """Each sweep becomes a point at the protocol's step amplitude."""
    run = run_with_spikes(hh_model, _step_protocol(), [[], [30.0], [20.0, 30.0, 40.0]])
    result = analyze_fi(run)
    assert result.current_steps == pytest.approx([0.0, 5.0, 10.0])
    assert [p.spike_count for p in result.points] == [0, 1, 3]
    assert result.points[2].mean_firing_rate == pytest.approx(100.0, rel=0.01)


def test_analyze_fi_takes_the_window_from_the_protocol(hh_model: Neuron) -> None:
    """Spikes before or after the protocol's stimulus window are not in-window."""
    run = run_with_spikes(hh_model, _step_protocol(), [[], [5.0, 30.0, 65.0], []])
    point = analyze_fi(run).points[1]
    assert point.spike_count == 1
    assert point.pre_stimulus_spike_count == 1


def test_analyze_fi_reuses_the_given_spike_analysis(hh_model: Neuron) -> None:
    """Spikes come from ap_results, not from the run's traces, when it is given."""
    protocol = _step_protocol()
    flat = run_with_spikes(hh_model, protocol)
    spiking = run_with_spikes(hh_model, protocol, [[], [30.0], [20.0, 40.0]])
    result = analyze_fi(flat, ap_results=analyze_run_aps(spiking))
    assert [p.spike_count for p in result.points] == [0, 1, 2]
    assert analyze_fi(flat, ap_results=analyze_run_aps(flat)) == analyze_fi(flat)


def test_analyze_fi_rejects_spike_analysis_of_some_sweeps(
    hh_model: Neuron,
) -> None:
    """ap_results must cover every sweep of the run in order."""
    run = run_with_spikes(hh_model, _step_protocol())
    with pytest.raises(ValueError, match="every sweep"):
        analyze_fi(run, ap_results=analyze_run_aps(run, [0, 1]))
    with pytest.raises(ValueError, match="every sweep"):
        analyze_fi(run, ap_results=analyze_run_aps(run, [2, 1, 0]))


def test_analyze_fi_rejects_a_single_sweep(hh_model: Neuron) -> None:
    """A run of one step is not an F-I family."""
    run = run_with_spikes(hh_model, _step_protocol(5.0, 5.0, 0.0))
    with pytest.raises(ValueError, match="at least 2 sweeps"):
        analyze_fi(run)


def test_analyze_fi_rejects_a_step_with_no_duration(hh_model: Neuron) -> None:
    """A protocol whose step lasts 0 ms has no stimulus window to score."""
    run = run_with_spikes(hh_model, _step_protocol(stimulus_duration=0.0))
    with pytest.raises(ValueError, match="no duration"):
        analyze_fi(run)


def test_analyze_fi_rejects_a_ramp(hh_model: Neuron) -> None:
    """A run that is not a family of current steps raises."""
    ramp = build_current_protocol(
        RAMP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        start_current=0.0,
        end_current=10.0,
    )
    with pytest.raises(
        ValueError, match="Current Clamp Step run, not a Current Clamp Ramp run"
    ):
        analyze_fi(run_with_spikes(hh_model, ramp))


def test_analyze_fi_rejects_voltage_clamp(hh_model: Neuron) -> None:
    """A voltage-clamp step family raises."""
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        min_stimulus=-60.0,
        max_stimulus=0.0,
        stimulus_step=30.0,
    )
    with pytest.raises(
        ValueError, match="Current Clamp Step run, not a Voltage Clamp Step"
    ):
        analyze_fi(run_with_spikes(hh_model, protocol))


def test_analyze_fi_convenience_properties_length(hh_model: Neuron) -> None:
    """Convenience list properties have length equal to the number of points."""
    result = analyze_fi(run_with_spikes(hh_model, _step_protocol()))
    assert len(result.mean_firing_rates) == 3
    assert len(result.initial_firing_rates) == 3
    assert len(result.steady_state_firing_rates) == 3


# ---------------------------------------------------------------------------
# estimate_rheobase — unit tests
# ---------------------------------------------------------------------------


def test_estimate_rheobase_brackets_the_first_spiking_step():
    """The rheobase is the first spiking step, bracketed by the silent step below."""
    fi = _make_fi_result(spike_counts=[0, 0, 3], current_steps=[5.0, 10.0, 15.0])
    estimate = estimate_rheobase(fi)
    assert estimate == RheobaseEstimate(
        rheobase=15.0,
        lowest_firing_step=15.0,
        highest_silent_step=10.0,
        fires_spontaneously=False,
    )


def test_estimate_rheobase_all_silent_has_no_rheobase():
    """With no spiking step the rheobase is None and the bracket starts at the top."""
    fi = _make_fi_result(spike_counts=[0, 0, 0], current_steps=[1.0, 2.0, 3.0])
    estimate = estimate_rheobase(fi)
    assert estimate.rheobase is None
    assert estimate.lowest_firing_step is None
    assert estimate.highest_silent_step == pytest.approx(3.0)
    assert estimate.fires_spontaneously is False


def test_estimate_rheobase_all_spiking_has_no_silent_step():
    """When the weakest step fires, the rheobase is at or below it."""
    fi = _make_fi_result(spike_counts=[2, 4, 6], current_steps=[5.0, 10.0, 20.0])
    estimate = estimate_rheobase(fi)
    assert estimate.rheobase == pytest.approx(5.0)
    assert estimate.highest_silent_step is None
    assert estimate.fires_spontaneously is False


def test_estimate_rheobase_single_spike_sufficient():
    """A sweep with exactly one spike qualifies as suprathreshold.

    spike_count == 1 means no ISI-derived firing rate, but the spike still
    constitutes rheobase-level excitation.
    """
    fi = _make_fi_result(spike_counts=[0, 1, 5], current_steps=[5.0, 10.0, 15.0])
    estimate = estimate_rheobase(fi)
    assert estimate.rheobase == pytest.approx(10.0)
    assert estimate.highest_silent_step == pytest.approx(5.0)


def test_estimate_rheobase_empty_points_has_nothing():
    """An FIAnalysisResult with no points has no rheobase and no bracket."""
    estimate = estimate_rheobase(FIAnalysisResult(points=[]))
    assert estimate == RheobaseEstimate(
        rheobase=None,
        lowest_firing_step=None,
        highest_silent_step=None,
        fires_spontaneously=False,
    )


def test_estimate_rheobase_accepts_points_in_any_order():
    """Points are sorted by current before the bracket is found."""
    fi = _make_fi_result(spike_counts=[3, 0, 0], current_steps=[15.0, 10.0, 5.0])
    estimate = estimate_rheobase(fi)
    assert estimate.rheobase == pytest.approx(15.0)
    assert estimate.highest_silent_step == pytest.approx(10.0)


def test_estimate_rheobase_ignores_silent_steps_above_the_first_firing_step():
    """A step silenced by depolarization block does not move the bracket."""
    fi = _make_fi_result(spike_counts=[0, 2, 5, 0], current_steps=[0.0, 4.0, 8.0, 12.0])
    estimate = estimate_rheobase(fi)
    assert estimate.rheobase == pytest.approx(4.0)
    assert estimate.highest_silent_step == pytest.approx(0.0)


def test_estimate_rheobase_spikes_before_stimulus_mean_spontaneous():
    """Spikes before the stimulus mark the neuron as spontaneous, with no rheobase."""
    fi = _make_fi_result(
        spike_counts=[0, 2, 5],
        current_steps=[0.0, 5.0, 10.0],
        pre_stimulus_spike_counts=[1, 0, 0],
    )
    estimate = estimate_rheobase(fi)
    assert estimate.fires_spontaneously is True
    assert estimate.rheobase is None
    assert estimate.lowest_firing_step == pytest.approx(5.0)
    assert estimate.highest_silent_step == pytest.approx(0.0)


def test_estimate_rheobase_firing_at_zero_current_is_spontaneous():
    """A neuron that fires during a 0 µA/cm² step has no rheobase."""
    fi = _make_fi_result(spike_counts=[3, 5], current_steps=[0.0, 5.0])
    estimate = estimate_rheobase(fi)
    assert estimate.fires_spontaneously is True
    assert estimate.rheobase is None
    assert estimate.lowest_firing_step == pytest.approx(0.0)
    assert estimate.highest_silent_step is None


def test_estimate_rheobase_firing_at_negative_current_is_spontaneous():
    """Firing during a hyperpolarizing step means the neuron fires on its own."""
    fi = _make_fi_result(spike_counts=[1, 0, 4], current_steps=[-5.0, 0.0, 5.0])
    estimate = estimate_rheobase(fi)
    assert estimate.fires_spontaneously is True
    assert estimate.rheobase is None
    assert estimate.lowest_firing_step == pytest.approx(-5.0)


def test_estimate_rheobase_silent_negative_steps_bracket_from_below():
    """Silent hyperpolarizing steps count as silent steps below the rheobase."""
    fi = _make_fi_result(spike_counts=[0, 0, 4], current_steps=[-5.0, -2.5, 5.0])
    estimate = estimate_rheobase(fi)
    assert estimate.rheobase == pytest.approx(5.0)
    assert estimate.highest_silent_step == pytest.approx(-2.5)
    assert estimate.fires_spontaneously is False


# ---------------------------------------------------------------------------
# estimate_fi_slope
# ---------------------------------------------------------------------------


def _curve(
    *steps: tuple[float, float | None] | tuple[float, float | None, bool],
) -> FIAnalysisResult:
    """Build an F-I result from the current and mean rate of each step.

    Args:
        *steps: ``(current, rate)`` or ``(current, rate, fires_throughout)``
            for each step. Without the flag, a step with a rate fires
            throughout and a step without one does not.

    Returns:
        The F-I result, with its points in the order given.
    """
    points = []
    for current, rate, *flag in steps:
        points.append(
            FIPoint(
                current_step=current,
                spike_count=0 if rate is None else 5,
                pre_stimulus_spike_count=0,
                mean_firing_rate=rate,
                initial_firing_rate=rate,
                steady_state_firing_rate=rate,
                fires_throughout=flag[0] if flag else rate is not None,
            )
        )
    return FIAnalysisResult(points=points)


_SATURATING = ((1.0, 10.0), (2.0, 30.0), (3.0, 45.0), (4.0, 50.0), (5.0, 50.0))


def test_fi_slope_of_a_linear_curve() -> None:
    """A line is recovered exactly, and silent steps stay out of the fit."""
    fi = _curve((0.0, None), (1.0, None), (2.0, 15.0), (3.0, 25.0), (4.0, 35.0))
    slope = estimate_fi_slope(fi)
    assert slope is not None
    assert slope.slope == pytest.approx(10.0)
    assert slope.intercept == pytest.approx(-5.0)
    assert (slope.lowest_step, slope.highest_step, slope.n_points) == (2.0, 4.0, 3)
    assert slope.r_squared == pytest.approx(1.0)
    assert slope.slope_hz_per_na is None


def test_fi_slope_of_a_saturating_curve_stops_at_the_plateau() -> None:
    """The fit ends at the weakest step that reaches the highest rate."""
    slope = estimate_fi_slope(_curve(*_SATURATING))
    assert slope is not None
    # Least squares over (1, 10), (2, 30), (3, 45), (4, 50).
    assert slope.slope == pytest.approx(13.5)
    assert slope.intercept == pytest.approx(0.0, abs=1e-9)
    assert (slope.lowest_step, slope.highest_step, slope.n_points) == (1.0, 4.0, 4)
    assert slope.r_squared == pytest.approx(1.0 - 57.5 / 968.75)


@pytest.mark.parametrize(
    "extra",
    [
        (6.0, 274.0, False),  # two spikes, then depolarization block
        (0.5, 250.0, False),  # an onset burst, then silence
        (6.0, 40.0),  # the rate falls while firing continues
        (6.0, None),  # silent at strong current
    ],
)
def test_fi_slope_leaves_out_steps_off_the_rising_part(extra: tuple) -> None:
    """Steps where firing stops, and steps above the peak, change nothing.

    Args:
        extra: A step to add to a saturating curve.
    """
    assert estimate_fi_slope(_curve(*_SATURATING, extra)) == estimate_fi_slope(
        _curve(*_SATURATING)
    )


@pytest.mark.parametrize(
    "steps",
    [
        (),
        ((1.0, None), (2.0, None)),
        ((1.0, None), (2.0, 20.0)),
        ((1.0, 20.0), (2.0, 90.0, False)),
        ((1.0, 50.0), (2.0, 40.0), (3.0, 30.0)),
        ((2.0, 20.0), (2.0, 30.0)),
    ],
    ids=[
        "no points",
        "all silent",
        "one firing step",
        "one sustained step",
        "rate falls from the weakest step",
        "one current",
    ],
)
def test_fi_slope_needs_two_currents_on_the_rising_part(steps: tuple) -> None:
    """Fewer than two different currents to fit gives no slope.

    Args:
        steps: The steps of the F-I curve.
    """
    assert estimate_fi_slope(_curve(*steps)) is None


def test_fi_slope_does_not_depend_on_the_order_of_points() -> None:
    """Points in any order give the same fit."""
    assert estimate_fi_slope(_curve(*reversed(_SATURATING))) == estimate_fi_slope(
        _curve(*_SATURATING)
    )


def test_fi_slope_keeps_repeated_currents() -> None:
    """Repeats of one current all count in the fit."""
    slope = estimate_fi_slope(_curve((1.0, 10.0), (1.0, 20.0), (3.0, 35.0)))
    assert slope is not None
    assert slope.n_points == 3
    assert slope.slope == pytest.approx(10.0)


def test_fi_slope_of_a_neuron_that_fires_without_a_step() -> None:
    """Steps of zero or negative current that fire are part of the fit."""
    slope = estimate_fi_slope(_curve((-1.0, 10.0), (0.0, 20.0), (1.0, 30.0)))
    assert slope is not None
    assert slope.lowest_step == -1.0
    assert slope.intercept == pytest.approx(20.0)


@pytest.mark.parametrize(
    ("area_cm2", "expected"), [(20e-6, 500.0), (None, None), (0.0, None), (-1.0, None)]
)
def test_fi_slope_for_absolute_current(
    area_cm2: float | None, expected: float | None
) -> None:
    """1 µA/cm² over 20e-6 cm² is 0.02 nA, so 10 Hz/(µA/cm²) is 500 Hz/nA.

    Args:
        area_cm2: Membrane area.
        expected: The absolute slope in Hz/nA.
    """
    slope = estimate_fi_slope(_curve((1.0, 10.0), (2.0, 20.0)), area_cm2=area_cm2)
    assert slope is not None
    if expected is None:
        assert slope.slope_hz_per_na is None
    else:
        assert slope.slope_hz_per_na == pytest.approx(expected)
