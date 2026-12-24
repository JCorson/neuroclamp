"""Unit tests for neuroclamp.analysis.passive_properties.

Covers spike-free spans of synthetic traces and the conversions from per-area
to absolute values. The measurement itself is tested in
tests/integration/test_membrane_test.py.
"""

import numpy as np
import pytest

from neuroclamp.analysis.passive_properties import (
    _SPIKE_GUARD_POST_MS,
    density_to_absolute_c_m,
    density_to_absolute_r_in,
    is_subthreshold,
    longest_subthreshold_run,
)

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


def test_longest_subthreshold_run_ends_before_the_upstroke_starts() -> None:
    """The slow rise between a step edge and the spike is not subthreshold."""
    time = _make_time(240.0)
    voltage = np.interp(
        time, [200.0, 200.2, 230.0, 230.5, 231.0], [-65.0, -55.0, -45.0, 30.0, -65.0]
    )

    run = longest_subthreshold_run(time, voltage)

    assert run is not None
    start_idx, stop_idx = run
    assert start_idx == 0
    assert 195.0 < float(time[stop_idx - 1]) < 200.0


def test_longest_subthreshold_run_spikes_throughout_returns_none() -> None:
    """Tightly-packed spikes leave no spike-free span; the function returns ``None``."""
    time, voltage = _flat_trace(duration_ms=300.0)
    # The voltage returns to baseline between spikes, so each is detected.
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
