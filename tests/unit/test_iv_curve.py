"""Unit tests for neuroclamp.analysis.iv_curve.

Covers compute_iv_point with synthetic traces and analyze_iv with hand-built
runs.
Integration tests against real HH simulations live in
tests/integration/test_iv_curve_simulation.py.
"""

import numpy as np
import pytest

from neuroclamp import ClampProtocol, build_current_protocol, build_voltage_protocol
from neuroclamp.analysis.iv_curve import (
    IVAnalysisResult,
    IVPoint,
    analyze_iv,
    compute_iv_point,
)
from neuroclamp.constants import INACTIVATION_PROTOCOL, RAMP_PROTOCOL, STEP_PROTOCOL
from tests._vc_runs import make_vc_run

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


def _current_trace(
    time: np.ndarray,
    stim_start_ms: float,
    stim_end_ms: float,
    peak_value: float,
    steady_value: float,
) -> np.ndarray:
    """Create a piecewise constant current trace for testing.

    Outside the stimulus window the current is zero.  During the stimulus it
    is set to ``peak_value`` for the first 90% of the window and
    ``steady_value`` for the last 10%.

    Args:
        time: Time axis in ms.
        stim_start_ms: Start of stimulus window (ms).
        stim_end_ms: End of stimulus window (ms).
        peak_value: Current value during the first 90% of the window.
        steady_value: Current value during the last 10% of the window.

    Returns:
        1-D current array in µA/cm².
    """
    current = np.zeros_like(time)
    i_start = int(np.searchsorted(time, stim_start_ms))
    i_end = int(np.searchsorted(time, stim_end_ms))
    n = i_end - i_start
    split = max(1, n - max(1, n // 10))
    current[i_start : i_start + split] = peak_value
    current[i_start + split : i_end] = steady_value
    return current


# ---------------------------------------------------------------------------
# compute_iv_point
# ---------------------------------------------------------------------------


def test_compute_iv_point_peak_inward():
    """Peak inward current is the minimum value within the stimulus window."""
    time = _make_time(50.0)
    current = _current_trace(time, 10.0, 40.0, -5.0, -1.0)
    point = compute_iv_point(time, current, 0.0, 10.0, 40.0)
    assert point.peak_inward_current == pytest.approx(-5.0)


def test_compute_iv_point_peak_outward():
    """Peak outward current is the maximum value within the stimulus window."""
    time = _make_time(50.0)
    current = _current_trace(time, 10.0, 40.0, 3.0, 1.0)
    point = compute_iv_point(time, current, 0.0, 10.0, 40.0)
    assert point.peak_outward_current == pytest.approx(3.0)


def test_compute_iv_point_steady_state():
    """Steady-state current is the mean of the last 10% of the stimulus window."""
    time = _make_time(50.0)
    current = _current_trace(time, 10.0, 40.0, -5.0, -1.5)
    point = compute_iv_point(time, current, 0.0, 10.0, 40.0)
    assert point.steady_state_current == pytest.approx(-1.5, abs=0.1)


def test_compute_iv_point_voltage_step_stored():
    """The supplied voltage_step is stored on the returned IVPoint."""
    time = _make_time(30.0)
    current = np.zeros_like(time)
    point = compute_iv_point(time, current, -40.0, 5.0, 25.0)
    assert point.voltage_step == pytest.approx(-40.0)


def test_compute_iv_point_returns_ivpoint_instance():
    """compute_iv_point returns an IVPoint dataclass instance."""
    time = _make_time(20.0)
    current = np.full_like(time, 2.0)
    point = compute_iv_point(time, current, 10.0, 5.0, 15.0)
    assert isinstance(point, IVPoint)


def test_compute_iv_point_flat_trace_inward_equals_outward():
    """A constant current trace has equal inward and outward peaks."""
    time = _make_time(30.0)
    current = np.full_like(time, -3.0)
    point = compute_iv_point(time, current, -3.0, 5.0, 25.0)
    assert point.peak_inward_current == pytest.approx(-3.0)
    assert point.peak_outward_current == pytest.approx(-3.0)


def test_compute_iv_point_outside_window_ignored():
    """Current outside the stimulus window does not affect computed metrics."""
    time = _make_time(50.0)
    # Put a large spike outside the window
    current = np.zeros_like(time)
    i_outside = int(np.searchsorted(time, 45.0))
    current[i_outside] = -100.0
    # Stimulus from 10 to 40 ms — all zeros there
    point = compute_iv_point(time, current, 0.0, 10.0, 40.0)
    assert point.peak_inward_current == pytest.approx(0.0)
    assert point.peak_outward_current == pytest.approx(0.0)


def test_compute_iv_point_empty_window_returns_zeros():
    """An impossible stimulus window (start >= end) returns zero metrics."""
    time = _make_time(20.0)
    current = np.full_like(time, -5.0)
    point = compute_iv_point(time, current, 0.0, 15.0, 15.0)
    assert point.peak_inward_current == pytest.approx(0.0)
    assert point.peak_outward_current == pytest.approx(0.0)
    assert point.steady_state_current == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# analyze_iv
# ---------------------------------------------------------------------------


def _step_protocol(
    stimulus_duration: float = 20.0, **overrides: float
) -> ClampProtocol:
    """Build a voltage-step family from -40 to +20 mV in 20 mV steps.

    Args:
        stimulus_duration: Duration of each step in ms.
        **overrides: Other builder parameters to change.

    Returns:
        The protocol record, whose stimulus window is (5, 5 + duration) ms.
    """
    params = {
        "pre_stimulus_duration": 5.0,
        "post_stimulus_duration": 5.0,
        "min_stimulus": -40.0,
        "max_stimulus": 20.0,
        "stimulus_step": 20.0,
    }
    params.update(overrides)
    return build_voltage_protocol(
        STEP_PROTOCOL, stimulus_duration=stimulus_duration, **params
    )


def _level_trace(time: np.ndarray, level: float) -> np.ndarray:
    """Give a sweep a peak of ``level / 10`` and a steady state of ``level / 20``.

    Args:
        time: Time axis in ms.
        level: The sweep's step voltage in mV.

    Returns:
        Current in µA/cm², zero outside the stimulus window (5, 25) ms.
    """
    return _current_trace(time, 5.0, 25.0, level / 10.0, level / 20.0)


def test_analyze_iv_measures_each_sweep_at_its_step_level():
    """Each sweep's current is reported at the protocol's level for it."""
    run = make_vc_run(_step_protocol(), _level_trace)

    result = analyze_iv(run)

    assert isinstance(result, IVAnalysisResult)
    assert result.voltage_steps == pytest.approx([-40.0, -20.0, 0.0, 20.0])
    assert result.peak_inward_currents == pytest.approx([-4.0, -2.0, 0.0, 1.0])
    assert result.peak_outward_currents == pytest.approx([-2.0, -1.0, 0.0, 2.0])
    assert result.steady_state_currents == pytest.approx([-2.0, -1.0, 0.0, 1.0])


def test_analyze_iv_ignores_current_outside_the_stimulus_window():
    """Current before the step and after it is not measured."""

    def trace(time: np.ndarray, level: float) -> np.ndarray:
        """Add large currents outside the (5, 25) ms window.

        Args:
            time: Time axis in ms.
            level: The sweep's step voltage in mV.

        Returns:
            Current in µA/cm².
        """
        current = _level_trace(time, level)
        current[time < 5.0] = -100.0
        current[time >= 25.0] = 100.0
        return current

    result = analyze_iv(make_vc_run(_step_protocol(), trace))

    assert result.peak_inward_currents == pytest.approx([-4.0, -2.0, 0.0, 1.0])
    assert result.peak_outward_currents == pytest.approx([-2.0, -1.0, 0.0, 2.0])


def test_analyze_iv_convenience_lists_match_points():
    """Convenience lists on IVAnalysisResult match the points list."""
    result = analyze_iv(make_vc_run(_step_protocol(), _level_trace))
    for i, point in enumerate(result.points):
        assert result.voltage_steps[i] == point.voltage_step
        assert result.peak_inward_currents[i] == point.peak_inward_current
        assert result.peak_outward_currents[i] == point.peak_outward_current
        assert result.steady_state_currents[i] == point.steady_state_current


def test_analyze_iv_accepts_a_one_millisecond_step():
    """A step of exactly the shortest measurable length is analyzed."""
    result = analyze_iv(make_vc_run(_step_protocol(stimulus_duration=1.0)))

    assert len(result.points) == 4


@pytest.mark.parametrize(
    ("protocol", "message"),
    [
        (
            build_voltage_protocol(
                INACTIVATION_PROTOCOL,
                min_stimulus=-100.0,
                max_stimulus=-40.0,
                stimulus_step=20.0,
            ),
            "not an Inactivation run.*Use analyze_inactivation",
        ),
        (
            build_voltage_protocol(RAMP_PROTOCOL),
            "needs a Voltage Clamp Step run, not a Voltage Clamp Ramp run",
        ),
        (
            build_current_protocol(
                STEP_PROTOCOL, min_stimulus=0.0, max_stimulus=10.0, stimulus_step=5.0
            ),
            "needs a Voltage Clamp Step run, not a Current Clamp Step run",
        ),
        (
            _step_protocol(min_stimulus=0.0, max_stimulus=0.0),
            "needs at least 2 sweeps, but the run has 1",
        ),
        (
            _step_protocol(stimulus_duration=0.5),
            "needs a stimulus of at least 1 ms.*lasts 0.5 ms",
        ),
    ],
    ids=["inactivation", "ramp", "current-clamp", "one-sweep", "short-step"],
)
def test_analyze_iv_rejects_a_run_it_cannot_measure(
    protocol: ClampProtocol, message: str
):
    """A run of the wrong protocol, one sweep or a too-short step raises.

    Args:
        protocol: The protocol of the rejected run.
        message: Pattern the error message must match.
    """
    with pytest.raises(ValueError, match=message):
        analyze_iv(make_vc_run(protocol))
