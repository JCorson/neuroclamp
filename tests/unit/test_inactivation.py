"""Unit tests for neuroclamp.analysis.inactivation.

Covers _inactivation_from_iv() with synthetic I-V data and edge cases, and
analyze_inactivation() with hand-built runs.
Integration tests against real HH simulations live in
tests/integration/test_inactivation_simulation.py.
"""

import numpy as np
import pytest

from neuroclamp import ClampProtocol, build_voltage_protocol
from neuroclamp.analysis.gv_curve import boltzmann
from neuroclamp.analysis.inactivation import (
    _inactivation_from_iv,
    analyze_inactivation,
)
from neuroclamp.analysis.iv_curve import IVAnalysisResult, IVPoint
from neuroclamp.constants import INACTIVATION_PROTOCOL, STEP_PROTOCOL
from tests._vc_runs import make_vc_run

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_iv_result(
    prepulse_voltages: list[float],
    peak_inward_currents: list[float],
) -> IVAnalysisResult:
    """Build a synthetic IVAnalysisResult for testing _inactivation_from_iv.

    Steady-state and peak-outward values are set to zero since they are not
    used by _inactivation_from_iv.

    Args:
        prepulse_voltages: Conditioning prepulse voltages in mV.
        peak_inward_currents: Corresponding test-pulse peak inward currents
            (µA/cm²).

    Returns:
        An IVAnalysisResult with one IVPoint per prepulse/current pair.
    """
    points = [
        IVPoint(
            voltage_step=v,
            peak_inward_current=i,
            peak_outward_current=0.0,
            steady_state_current=0.0,
        )
        for v, i in zip(prepulse_voltages, peak_inward_currents)
    ]
    return IVAnalysisResult(points=points)


# ---------------------------------------------------------------------------
# _inactivation_from_iv() — unit tests
# ---------------------------------------------------------------------------


def test_inactivation_from_iv_normalization():
    """h∞ values are I_peak / I_peak_max (normalized by the most-negative peak)."""
    prepulses = [-100.0, -80.0, -60.0, -40.0]
    peaks = [-100.0, -100.0, -50.0, -10.0]
    result = _inactivation_from_iv(_make_iv_result(prepulses, peaks))
    assert result.h_normalized_values == pytest.approx([1.0, 1.0, 0.5, 0.1])


def test_inactivation_from_iv_sorted_by_prepulse():
    """Output points are sorted by ascending prepulse voltage."""
    # Supplied out of order; -100 has the largest inward current.
    prepulses = [-40.0, -100.0, -60.0]
    peaks = [-10.0, -100.0, -50.0]
    result = _inactivation_from_iv(_make_iv_result(prepulses, peaks))
    assert result.prepulse_voltages == [-100.0, -60.0, -40.0]
    assert result.h_normalized_values == pytest.approx([1.0, 0.5, 0.1])


def test_inactivation_from_iv_clamps_to_unit_range():
    """A non-negative test-pulse peak (full inactivation) maps to h∞ = 0.0."""
    prepulses = [-100.0, -60.0, -20.0]
    # Last sweep is net outward at the test pulse → ratio would be negative.
    peaks = [-200.0, -80.0, 5.0]
    result = _inactivation_from_iv(_make_iv_result(prepulses, peaks))
    h = result.h_normalized_values
    assert h[0] == pytest.approx(1.0)
    assert h[1] == pytest.approx(0.4)
    assert h[2] == 0.0
    for value in h:
        assert 0.0 <= value <= 1.0


def test_inactivation_from_iv_boltzmann_recovers_params():
    """The decreasing-Boltzmann fit recovers v_half and k from a known sigmoid."""
    v_half_true = -65.0
    k_true = 8.0
    i_max = -120.0  # µA/cm² at full availability
    prepulses = np.linspace(-120.0, -20.0, 11)
    # I_peak(V) = i_max * h∞(V), with h∞(V) = boltzmann(V, v_half, -k).
    peaks = [float(i_max * boltzmann(v, v_half_true, -k_true)) for v in prepulses]
    result = _inactivation_from_iv(_make_iv_result(prepulses.tolist(), peaks))
    assert result.boltzmann.converged is True
    assert result.boltzmann.v_half == pytest.approx(v_half_true, abs=1.5)
    assert result.boltzmann.k == pytest.approx(k_true, abs=1.5)


def test_inactivation_from_iv_curve_is_decreasing():
    """For a monotone synthetic input the h∞ values are non-increasing."""
    prepulses = np.linspace(-120.0, -20.0, 11)
    peaks = [float(-100.0 * boltzmann(v, -60.0, -7.0)) for v in prepulses]
    result = _inactivation_from_iv(_make_iv_result(prepulses.tolist(), peaks))
    h = result.h_normalized_values
    assert all(h[i + 1] <= h[i] + 1e-9 for i in range(len(h) - 1))


def test_inactivation_from_iv_empty_iv_result():
    """An empty IVAnalysisResult produces an empty result with no fit."""
    result = _inactivation_from_iv(IVAnalysisResult(points=[]))
    assert result.points == []
    assert result.boltzmann.converged is False


def test_inactivation_from_iv_single_point():
    """A single point yields one record but no Boltzmann fit (< 2 points)."""
    result = _inactivation_from_iv(_make_iv_result([-80.0], [-50.0]))
    assert len(result.points) == 1
    assert result.h_normalized_values == pytest.approx([1.0])
    assert result.boltzmann.converged is False


def test_inactivation_from_iv_all_non_negative_peaks():
    """No inward current at any prepulse → all h∞ = 0.0 and no fit."""
    prepulses = [-100.0, -60.0, -20.0]
    peaks = [0.0, 0.0, 1.0]
    result = _inactivation_from_iv(_make_iv_result(prepulses, peaks))
    assert result.h_normalized_values == [0.0, 0.0, 0.0]
    assert result.boltzmann.converged is False


def test_inactivation_from_iv_convenience_properties_match_points():
    """Convenience list properties match the underlying points list."""
    prepulses = [-100.0, -60.0, -20.0]
    peaks = [-100.0, -40.0, -10.0]
    result = _inactivation_from_iv(_make_iv_result(prepulses, peaks))
    for i, pt in enumerate(result.points):
        assert result.prepulse_voltages[i] == pt.prepulse_voltage
        assert result.peak_inward_currents[i] == pt.peak_inward_current
        assert result.h_normalized_values[i] == pt.h_normalized


# ---------------------------------------------------------------------------
# analyze_inactivation() — runs
# ---------------------------------------------------------------------------


def _test_pulse_trace(time: np.ndarray, prepulse: float) -> np.ndarray:
    """Give a sweep a large prepulse current and an h∞-scaled test-pulse peak.

    The test pulse is the stimulus window (10, 40) ms of the builder's defaults;
    its current is ``-10 * h∞(prepulse)`` with h∞ half-inactivated at -60 mV.

    Args:
        time: Time axis in ms.
        prepulse: The sweep's conditioning prepulse voltage in mV.

    Returns:
        Current in µA/cm².
    """
    current = np.full_like(time, -1000.0)
    test = (time >= 10.0) & (time < 40.0)
    current[test] = -10.0 * float(boltzmann(prepulse, -60.0, -7.0))
    current[time >= 40.0] = 0.0
    return current


def _inactivation_protocol(stimulus_duration: float = 30.0) -> ClampProtocol:
    """Build a two-pulse protocol with prepulses from -100 to -20 mV.

    Args:
        stimulus_duration: Duration of the test pulse in ms.

    Returns:
        The protocol record.
    """
    return build_voltage_protocol(
        INACTIVATION_PROTOCOL,
        stimulus_duration=stimulus_duration,
        min_stimulus=-100.0,
        max_stimulus=-20.0,
        stimulus_step=10.0,
    )


def test_analyze_inactivation_measures_the_test_pulse_at_each_prepulse():
    """Only the test pulse is measured, at each sweep's prepulse voltage."""
    run = make_vc_run(_inactivation_protocol(), _test_pulse_trace)

    result = analyze_inactivation(run)

    expected_h = [float(boltzmann(v, -60.0, -7.0)) for v in result.prepulse_voltages]
    assert result.prepulse_voltages == pytest.approx(
        [-100.0, -90.0, -80.0, -70.0, -60.0, -50.0, -40.0, -30.0, -20.0]
    )
    assert result.h_normalized_values == pytest.approx(
        [h / max(expected_h) for h in expected_h]
    )
    assert result.boltzmann.converged
    assert result.boltzmann.v_half == pytest.approx(-60.0, abs=0.5)


def test_analyze_inactivation_rejects_a_step_run():
    """A Step run has no conditioning prepulse to plot against."""
    protocol = build_voltage_protocol(
        STEP_PROTOCOL, min_stimulus=-40.0, max_stimulus=20.0, stimulus_step=20.0
    )

    with pytest.raises(
        ValueError,
        match="needs a Voltage Clamp Inactivation run, not a Voltage Clamp Step run",
    ):
        analyze_inactivation(make_vc_run(protocol))


def test_analyze_inactivation_rejects_a_short_test_pulse():
    """A test pulse shorter than 1 ms cannot reach a steady state."""
    run = make_vc_run(_inactivation_protocol(stimulus_duration=0.5))

    with pytest.raises(ValueError, match="at least 1 ms"):
        analyze_inactivation(run)


def test_analyze_inactivation_rejects_a_single_prepulse():
    """A step larger than the prepulse range leaves one sweep and no curve."""
    protocol = build_voltage_protocol(
        INACTIVATION_PROTOCOL,
        min_stimulus=-100.0,
        max_stimulus=-90.0,
        stimulus_step=50.0,
    )

    with pytest.raises(ValueError, match="at least 2 sweeps"):
        analyze_inactivation(make_vc_run(protocol))
