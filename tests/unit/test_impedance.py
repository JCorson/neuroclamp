"""Unit tests for neuroclamp.analysis.impedance.

Covers the array-level impedance computation with synthetic
stimulus/response signals and edge cases.  Run-level tests live in
tests/unit/test_impedance_run.py.  Integration tests against real simulations live in
tests/integration/test_impedance_simulation.py.
"""

import numpy as np
import pytest

import neuroclamp
from neuroclamp.analysis.impedance import _impedance_profile

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FS_HZ = 1000.0  # Sampling rate for the synthetic signals.
_DT_MS = 1000.0 / _FS_HZ
_DURATION_MS = 4000.0
_F_START = 1.0
_F_END = 100.0
_AMP = 0.05  # Small chirp amplitude so |Z|·amplitude stays subthreshold.
_BASELINE_MV = -65.0  # Physiological resting potential for the response trace.


def _chirp_and_time(
    duration_ms: float = _DURATION_MS,
    f_start: float = _F_START,
    f_end: float = _F_END,
    amplitude: float = _AMP,
    dc_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a chirp stimulus and matching time axis at ``_FS_HZ``.

    Args:
        duration_ms: Total duration in ms.
        f_start: Starting frequency of the sweep in Hz.
        f_end: Ending frequency of the sweep in Hz.
        amplitude: Chirp amplitude.
        dc_offset: DC offset added to the chirp.

    Returns:
        Tuple of (time array in ms, chirp current array).
    """
    current = neuroclamp.ChirpProtocol(
        sampling_frequency=_FS_HZ,
        pre_stimulus_duration=0.0,
        stimulus_duration=duration_ms,
        post_stimulus_duration=0.0,
        dc_offset=dc_offset,
        amplitude=amplitude,
        start_frequency=f_start,
        end_frequency=f_end,
    ).stimulus[0]
    time = np.arange(current.size, dtype=float) * _DT_MS
    return time, current


def _apply_transfer_function(current: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    """Apply a frequency-domain transfer function to a real signal.

    Args:
        current: Real-valued input signal.
        transfer: Complex transfer function evaluated at ``rfftfreq`` bins.

    Returns:
        The filtered real-valued output signal, same length as ``current``.
    """
    return np.fft.irfft(transfer * np.fft.rfft(current), n=current.size)


def _window_end(time: np.ndarray) -> float:
    """Return a window-end time that includes the final sample of ``time``.

    Args:
        time: Ascending time axis in ms.

    Returns:
        A value slightly past ``time[-1]`` so the ``t < stim_end`` mask keeps
        every sample.
    """
    return float(time[-1]) + _DT_MS


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_pure_resistor_flat_magnitude() -> None:
    """A pure resistor (V = R·I + V_rest) yields flat |Z| ≈ R and zero phase."""
    resistance = 50.0  # kΩ·cm²
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + resistance * current

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    assert result.resonance_frequency is None
    assert result.peak_impedance is None
    assert result.quality_factor is None
    # max_impedance is always populated, even with no resonance.
    assert result.max_impedance == pytest.approx(resistance, rel=1e-6)
    mag = np.asarray(result.magnitude)
    phase = np.asarray(result.phase)
    assert mag == pytest.approx(resistance, rel=1e-6)
    assert phase == pytest.approx(0.0, abs=1e-6)


def test_resistor_with_dc_offset_subtracted() -> None:
    """DC offsets on V and I are removed before the FFT, leaving |Z| ≈ R."""
    resistance = 30.0  # kΩ·cm²
    time, chirp_ac = _chirp_and_time()
    current = chirp_ac + 5.0  # I carries a DC offset of 5.0.
    voltage = _BASELINE_MV + resistance * chirp_ac  # V carries a different offset.

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    assert np.asarray(result.magnitude) == pytest.approx(resistance, rel=1e-6)
    assert np.asarray(result.phase) == pytest.approx(0.0, abs=1e-6)


def test_first_order_lowpass_no_interior_peak() -> None:
    """A one-pole low-pass response has its |Z| max at the band edge, no f_R."""
    tau_s = 0.05  # 50 ms membrane time constant
    time, current = _chirp_and_time()
    freqs = np.fft.rfftfreq(current.size, d=1.0 / _FS_HZ)
    transfer = 1.0 / (1.0 + 1j * 2.0 * np.pi * freqs * tau_s)
    voltage = _BASELINE_MV + _apply_transfer_function(current, transfer)

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    assert result.resonance_frequency is None
    assert result.quality_factor is None
    mag = np.asarray(result.magnitude)
    assert int(np.argmax(mag)) == 0
    assert mag[0] > mag[-1]


def test_synthetic_resonance_detects_f_r() -> None:
    """A second-order band-pass response yields an interior f_R and finite Q."""
    f0 = 8.0
    q0 = 2.0
    time, current = _chirp_and_time()
    freqs = np.fft.rfftfreq(current.size, d=1.0 / _FS_HZ)
    ratio = freqs / f0
    transfer = 1.0 / (1.0 - ratio**2 + 1j * ratio / q0)
    voltage = _BASELINE_MV + _apply_transfer_function(current, transfer)

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    assert result.resonance_frequency == pytest.approx(f0, abs=2.0)
    assert result.peak_impedance is not None
    assert result.quality_factor is not None
    assert result.quality_factor > 0.3
    # When a resonance is reported, the resonance peak *is* the band maximum.
    assert result.peak_impedance == pytest.approx(result.max_impedance)
    # The interior peak should clearly exceed the band edges.
    mag = np.asarray(result.magnitude)
    assert result.peak_impedance > mag[0]
    assert result.peak_impedance > mag[-1]


def test_shallow_interior_bump_reports_no_resonance() -> None:
    """A barely-underdamped 2nd-order low-pass has an interior |Z| max but no resonance.

    With ``Q0`` just above the ``1/√2`` threshold the response has a genuine
    interior maximum, but it rises only a fraction of a percent above the
    low-frequency reference — well below the prominence margin — so
    ``resonance_frequency``, ``peak_impedance`` and ``quality_factor`` are all
    ``None`` together (a "resonance" with no measurable −3 dB width is just
    ripple on a passive response).  The magnitude/phase spectra are still
    populated.
    """
    f0 = 30.0
    q0 = 0.72  # just above 1/sqrt(2) ≈ 0.707 → a tiny interior peak exists
    time, current = _chirp_and_time()
    freqs = np.fft.rfftfreq(current.size, d=1.0 / _FS_HZ)
    ratio = freqs / f0
    transfer = 1.0 / (1.0 - ratio**2 + 1j * ratio / q0)
    voltage = _BASELINE_MV + _apply_transfer_function(current, transfer)

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    mag = np.asarray(result.magnitude)
    # There IS an interior maximum...
    assert 0 < int(np.argmax(mag)) < mag.size - 1
    # ...but it is too shallow to be reported as a resonance.
    assert result.resonance_frequency is None
    assert result.peak_impedance is None
    assert result.quality_factor is None
    assert len(result.magnitude) == len(result.phase) > 0


def test_band_restriction() -> None:
    """The analysis band is clipped to [f_start, f_end]."""
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + 10.0 * current

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), 10.0, 50.0
    )

    assert result.f_start == 10.0
    assert result.f_end == 50.0
    freqs = np.asarray(result.frequencies)
    assert freqs.min() >= 10.0
    assert freqs.max() <= 50.0


def test_interior_stimulus_dropout_does_not_spike_the_estimate() -> None:
    """A near-zero interior stimulus FFT bin is dropped, not divided through.

    The voltage carries the full chirp's content (response of a pure resistor
    R), but the *stimulus* trace has one in-band FFT bin zeroed out — so a naive
    ``V̂ / Î`` would blow up to infinity at that bin and steal the resonance
    peak.  Instead the analysis keeps only the longest contiguous run of usable
    bins, so ``|Z|`` stays flat ≈ R, finite, with no spurious resonance.
    """
    resistance = 25.0  # kΩ·cm²
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + resistance * current  # response to the *full* chirp
    # Knock out a single in-band FFT bin of the recorded stimulus only.
    spectrum = np.fft.rfft(current)
    band_freqs = np.fft.rfftfreq(current.size, d=1.0 / _FS_HZ)
    in_band = np.flatnonzero((band_freqs >= _F_START) & (band_freqs <= _F_END))
    spectrum[int(np.median(in_band))] = 0.0
    notched_current = np.fft.irfft(spectrum, n=current.size)

    result = _impedance_profile(
        time, voltage, notched_current, 0.0, _window_end(time), _F_START, _F_END
    )

    mag = np.asarray(result.magnitude)
    assert np.all(np.isfinite(mag))
    assert mag == pytest.approx(resistance, rel=1e-6)
    assert result.resonance_frequency is None
    assert result.max_impedance == pytest.approx(resistance, rel=1e-6)


def test_short_window_raises() -> None:
    """A chirp window shorter than the minimum raises, giving its length."""
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + 10.0 * current

    with pytest.raises(ValueError, match="The chirp lasts 10 ms"):
        _impedance_profile(time, voltage, current, 0.0, 10.0, _F_START, _F_END)


def test_band_that_does_not_rise_raises() -> None:
    """A band with f_end <= f_start raises, giving the band."""
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + 10.0 * current

    with pytest.raises(ValueError, match="sweeps from 50 Hz to 50 Hz"):
        _impedance_profile(time, voltage, current, 0.0, _window_end(time), 50.0, 50.0)


def test_non_finite_trace_raises() -> None:
    """A NaN in the voltage trace raises."""
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + 10.0 * current
    voltage[100] = np.nan

    with pytest.raises(ValueError, match="NaN or infinite"):
        _impedance_profile(
            time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
        )


def test_too_few_band_bins_raises() -> None:
    """A band wide enough in Hz but with too few FFT bins raises."""
    time, current = _chirp_and_time(duration_ms=200.0)
    voltage = _BASELINE_MV + 10.0 * current

    # 200 ms at 1 kHz → 5 Hz frequency resolution → a 1 Hz band holds < 8 bins.
    with pytest.raises(ValueError, match="The chirp gives only 1 FFT bin between"):
        _impedance_profile(time, voltage, current, 0.0, 200.0, 49.0, 50.0)


def test_too_few_band_bins_in_a_spike_free_segment_raises() -> None:
    """A spike-free segment with too few bins in the band suggests fewer spikes.

    One spike leaves a segment of nearly 4 s (about 0.26 Hz resolution), so a
    1 Hz band holds only a few bins; the remedy is to lengthen the spike-free
    segment rather than the chirp.
    """
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + 10.0 * current
    voltage[(time >= 100.0) & (time < 105.0)] = 30.0

    with pytest.raises(
        ValueError, match=r"ms spike-free segment gives only \d FFT bins"
    ) as excinfo:
        _impedance_profile(time, voltage, current, 0.0, _window_end(time), 49.0, 50.0)
    assert "to lengthen the spike-free segment" in str(excinfo.value)


def test_spikes_throughout_raise() -> None:
    """Spikes covering the entire window leave no spike-free segment to measure.

    Spikes tiled every 50 ms make every excised guard window butt against the
    next, so no segment of the 50 ms minimum remains.
    """
    time, current = _chirp_and_time(amplitude=1.0)
    voltage = np.full_like(time, _BASELINE_MV)
    # Spike every 50 ms (= _REFRACTORY_SAMPLES at this 1 kHz sample rate, so
    # each event is detected) across the entire trace.
    for center_ms in np.arange(50.0, _DURATION_MS, 50.0):
        spike_window = (time >= center_ms) & (time < center_ms + 5.0)
        voltage[spike_window] = 30.0

    with pytest.raises(ValueError, match="spike-free segment"):
        _impedance_profile(
            time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
        )


def test_stimulus_without_varying_current_raises() -> None:
    """A constant current has no power in the band once its DC is removed."""
    time, _ = _chirp_and_time()
    current = np.full_like(time, 2.0)
    voltage = _BASELINE_MV + 10.0 * current

    with pytest.raises(ValueError, match="injects no varying current"):
        _impedance_profile(
            time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
        )


def test_stimulus_power_in_too_few_bins_raises() -> None:
    """A pure sine puts its power in one FFT bin, too few to form a profile.

    A 10 Hz sine over 4 s falls exactly on one FFT bin, so every other bin in
    the band holds far less than the usable fraction of the maximum.
    """
    time, _ = _chirp_and_time()
    current = _AMP * np.sin(2.0 * np.pi * 10.0 * time / 1000.0)
    voltage = _BASELINE_MV + 10.0 * current

    with pytest.raises(ValueError, match="Only 1 FFT bin in a row"):
        _impedance_profile(
            time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
        )


def test_recovers_profile_from_spike_free_segment() -> None:
    """A brief spike + a quiet resonator recovers via the sub-window fallback.

    The full chirp window contains a spike, but the spike-free remainder is long
    enough (≫ the 50 ms minimum) to carry an FFT, so the analysis returns a
    profile and reports the analyzed sub-window duration.  The reported band
    is narrower than the requested band because the recovered segment covers
    only the late portion of the linear frequency sweep.
    """
    f0 = 8.0
    q0 = 2.0
    time, current = _chirp_and_time()
    freqs = np.fft.rfftfreq(current.size, d=1.0 / _FS_HZ)
    ratio = freqs / f0
    transfer = 1.0 / (1.0 - ratio**2 + 1j * ratio / q0)
    voltage = _BASELINE_MV + _apply_transfer_function(current, transfer)
    # Inject one synthetic spike near the start of the trace.
    spike_window = (time >= 100.0) & (time < 105.0)
    voltage[spike_window] = 30.0

    result = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    assert result.analyzed_window_ms is not None
    # The recovered window covers everything past the spike + guard padding,
    # which on a 4000 ms trace is well over 3500 ms.
    assert result.analyzed_window_ms > _DURATION_MS - 200.0
    # ``f_start`` / ``f_end`` report the requested band; the actually-covered
    # band lives in ``frequencies``.
    assert result.f_start == _F_START
    assert result.f_end == _F_END
    assert min(result.frequencies) >= _F_START


def test_absolute_conversion_with_area() -> None:
    """Supplying area_cm2 fills the absolute MΩ spectrum; omitting it leaves it None."""
    resistance = 40.0  # kΩ·cm²
    area_cm2 = 2.0e-5
    time, current = _chirp_and_time()
    voltage = _BASELINE_MV + resistance * current

    with_area = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END, area_cm2
    )
    without_area = _impedance_profile(
        time, voltage, current, 0.0, _window_end(time), _F_START, _F_END
    )

    assert without_area.magnitude_mohm is None
    assert without_area.max_impedance_mohm is None
    assert with_area.magnitude_mohm is not None
    assert len(with_area.magnitude_mohm) == len(with_area.magnitude)
    expected = resistance / area_cm2 / 1000.0
    assert np.asarray(with_area.magnitude_mohm) == pytest.approx(expected, rel=1e-6)
    assert with_area.max_impedance_mohm == pytest.approx(expected, rel=1e-6)
    assert with_area.area_cm2 == area_cm2
