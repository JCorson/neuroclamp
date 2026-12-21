"""Membrane impedance profile from a chirp current-clamp run.

Provides :func:`analyze_impedance` for computing the FFT-based membrane
impedance ``Z(f) = V̂(f) / Î(f)`` of a current-clamp Chirp run over the band
its linear frequency sweep covers.  Neurons with Ih/HCN
channels show subthreshold resonance — an interior peak in ``|Z(f)|`` —
which this analysis quantifies via the resonance frequency ``f_R`` and the
quality factor ``Q``.

Data classes:
    ImpedanceProfile: Impedance magnitude/phase spectra and resonance metrics.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast

import numpy as np

from neuroclamp.analysis._run_checks import _require_protocol
from neuroclamp.analysis._units import CM2, DEG, HZ, KOHM_CM2, MOHM, MS, UNITLESS
from neuroclamp.analysis.passive_properties import (
    density_to_absolute_r_in,
    longest_subthreshold_run,
)
from neuroclamp.protocols.clamp_protocol import ChirpProtocol

if TYPE_CHECKING:
    from neuroclamp.runs import ClampRun

#: Minimum chirp-window duration (ms) required for a meaningful spectrum.  A
#: shorter window gives a frequency resolution too coarse to resolve a
#: subthreshold resonance peak.
_MIN_WINDOW_MS: float = 50.0

#: Minimum number of FFT bins that must fall inside the analysis band for the
#: result to be considered meaningful.
_MIN_BAND_BINS: int = 8

#: Fractional margin by which the ``|Z|`` peak must exceed the low-frequency
#: reference to be considered for a genuine resonance (rather than measurement
#: ripple on an otherwise monotone passive response).  Clearing this margin is
#: necessary but not sufficient — a resonance is only reported when the peak
#: also has a bracketable -3 dB half-power width (see :func:`_quality_factor`).
_RESONANCE_REL_MARGIN: float = 0.05

#: A linear chirp's spectral power tapers toward the band edges (and can have
#: occasional interior dropouts from spectral leakage).  After forming the
#: in-band spectrum the analysis keeps only the longest *contiguous* run of FFT
#: bins whose stimulus magnitude is at least this fraction of the in-band
#: maximum, so that dividing by a near-zero stimulus cannot inflate the
#: estimate at the band edges or spike it at an interior dropout.
_MIN_STIM_FRAC: float = 0.05

#: Windowed traces returned by :func:`_prepare_impedance_window`:
#: ``(t_win, v_win, i_win, analyzed_window_ms)`` where ``analyzed_window_ms`` is
#: ``None`` for the full chirp window or the sub-window duration in ms.
_PreparedWindow = tuple[np.ndarray, np.ndarray, np.ndarray, float | None]


@dataclasses.dataclass(frozen=True)
class ImpedanceProfile:
    """Membrane impedance profile from a chirp current-clamp run.

    The per-area spectra (``magnitude``) and the band-maximum impedance
    (``max_impedance``) are always populated.  When the run's neuron declares
    its membrane area, the absolute counterparts (``magnitude_mohm``,
    ``max_impedance_mohm``, ``peak_impedance_mohm``) are filled in too —
    analogous to the per-area / absolute split in
    :class:`~neuroclamp.analysis.passive_properties.PassiveProperties`.

    ``resonance_frequency``, ``peak_impedance`` and ``quality_factor`` are all
    ``None`` together unless ``|Z(f)|`` has a genuine resonance — an interior
    peak that both rises meaningfully above the low-frequency reference *and*
    has a half-power (−3 dB) width that can be bracketed inside the analysis
    band and is at least one FFT bin wide.  A passive low-pass cell, or one
    whose mild interior bump has no bracketable bandwidth, reports ``None`` for
    all three; its ``max_impedance`` (the band-edge value, ≈ the input
    impedance) is still available.

    Attributes:
        frequencies: Analysis-band frequency axis in Hz, ascending.
        magnitude: ``|Z(f)|`` in kΩ·cm² (``|V̂ / Î|`` where V̂ is in mV and
            Î is in µA/cm²), aligned to ``frequencies``.
        phase: ``∠Z(f)`` in degrees, aligned to ``frequencies``; positive
            values mean the voltage leads the current.
        max_impedance: The maximum of ``|Z(f)|`` over the analysis band in
            kΩ·cm².  For a cell with a genuine resonance this equals
            ``peak_impedance``; for a passive low-pass cell it is the
            lowest-frequency (≈ DC) value, i.e. roughly the input impedance.
            Always populated.
        resonance_frequency: Frequency of the ``|Z|`` resonance peak in Hz, or
            ``None`` when there is no genuine resonance (the maximum lies at a
            band edge, does not clear the prominence margin, or has no
            bracketable −3 dB width).
        peak_impedance: ``|Z|`` at ``resonance_frequency`` in kΩ·cm², or
            ``None`` when there is no genuine resonance.  When non-``None`` it
            is identical to ``max_impedance`` (the resonance peak *is* the
            band maximum).
        quality_factor: Dimensionless ``Q = f_R / FWHM`` where FWHM is the
            full width of the ``|Z|`` peak at the half-power (−3 dB) level, or
            ``None`` when there is no genuine resonance.
        magnitude_mohm: ``|Z(f)|`` converted to absolute MΩ when the neuron
            declares its area; ``None`` otherwise.
        max_impedance_mohm: ``max_impedance`` in MΩ when the neuron declares
            its area; ``None`` otherwise.
        peak_impedance_mohm: Absolute peak impedance in MΩ when the neuron
            declares its area and a genuine resonance exists; ``None``
            otherwise.
        area_cm2: The neuron's membrane surface area in cm², used for the
            absolute conversion, or ``None`` when it declares none.
        f_start: The chirp's start frequency in Hz, the lower edge of the
            analysis band.
        f_end: The chirp's end frequency in Hz, the upper edge of the analysis
            band.
        analyzed_window_ms: ``None`` when the full chirp window was analyzed.
            Otherwise the duration in ms of the spike-free sub-window that was
            analyzed instead (the chirp contained spikes; impedance was
            recovered from the longest contiguous spike-free segment, which
            covers only a sub-band of ``[f_start, f_end]`` — see
            ``frequencies[0]`` / ``frequencies[-1]`` for the actually-covered
            band).
    """

    frequencies: list[float] = dataclasses.field(metadata=HZ)
    magnitude: list[float] = dataclasses.field(metadata=KOHM_CM2)
    phase: list[float] = dataclasses.field(metadata=DEG)
    max_impedance: float = dataclasses.field(metadata=KOHM_CM2)
    resonance_frequency: float | None = dataclasses.field(metadata=HZ)
    peak_impedance: float | None = dataclasses.field(metadata=KOHM_CM2)
    quality_factor: float | None = dataclasses.field(metadata=UNITLESS)
    magnitude_mohm: list[float] | None = dataclasses.field(default=None, metadata=MOHM)
    max_impedance_mohm: float | None = dataclasses.field(default=None, metadata=MOHM)
    peak_impedance_mohm: float | None = dataclasses.field(default=None, metadata=MOHM)
    area_cm2: float | None = dataclasses.field(default=None, metadata=CM2)
    f_start: float = dataclasses.field(default=0.0, metadata=HZ)
    f_end: float = dataclasses.field(default=0.0, metadata=HZ)
    analyzed_window_ms: float | None = dataclasses.field(default=None, metadata=MS)


def _half_power_crossing(
    frequencies: np.ndarray,
    magnitude: np.ndarray,
    peak_idx: int,
    half_power: float,
    direction: int,
) -> float | None:
    """Find the frequency where ``|Z|`` falls to the half-power level.

    Walks outward from ``peak_idx`` in ``direction`` (``-1`` toward lower
    frequencies, ``+1`` toward higher) to the first bin at or below
    ``half_power``, then linearly interpolates the crossing frequency between
    that bin and its inward neighbor.

    Args:
        frequencies: Analysis-band frequency axis in Hz, ascending.
        magnitude: ``|Z(f)|`` aligned to ``frequencies``.
        peak_idx: Index of the ``|Z|`` peak within the band.
        half_power: Magnitude threshold (peak / sqrt(2)).
        direction: ``-1`` to search toward lower bins, ``+1`` toward higher.

    Returns:
        The interpolated crossing frequency in Hz, or ``None`` when the
        threshold is never reached before the band edge.
    """
    idx = peak_idx
    n = magnitude.size
    while 0 <= idx + direction < n:
        nxt = idx + direction
        if magnitude[nxt] <= half_power:
            m0, m1 = float(magnitude[idx]), float(magnitude[nxt])
            f0, f1 = float(frequencies[idx]), float(frequencies[nxt])
            if m0 == m1:
                return f1
            return f0 + (half_power - m0) * (f1 - f0) / (m1 - m0)
        idx = nxt
    return None


def _quality_factor(
    frequencies: np.ndarray,
    magnitude: np.ndarray,
    peak_idx: int,
) -> float | None:
    """Estimate the resonance quality factor ``Q = f_R / FWHM``.

    FWHM is the full width of the ``|Z|`` peak at the half-power (−3 dB) level,
    i.e. where ``|Z|`` equals ``peak / sqrt(2)``.  The half-power crossings on
    each side of the peak are found by linear interpolation between bracketing
    FFT bins.  A peak narrower than the FFT frequency resolution is not
    resolved and is rejected (this also screens out lone single-bin spikes,
    e.g. from an interior stimulus dropout).

    Args:
        frequencies: Analysis-band frequency axis in Hz, ascending and
            uniformly spaced.
        magnitude: ``|Z(f)|`` aligned to ``frequencies``.
        peak_idx: Index of the ``|Z|`` peak within the band.

    Returns:
        The quality factor, or ``None`` when either half-power crossing cannot
        be bracketed inside the band, the bracketed width is non-positive, or
        the width is narrower than the frequency resolution.
    """
    half_power = float(magnitude[peak_idx]) / np.sqrt(2.0)
    f_low = _half_power_crossing(frequencies, magnitude, peak_idx, half_power, -1)
    f_high = _half_power_crossing(frequencies, magnitude, peak_idx, half_power, +1)
    if f_low is None or f_high is None:
        return None
    fwhm = f_high - f_low
    df = float(frequencies[1] - frequencies[0])
    if fwhm < df:
        return None
    return float(frequencies[peak_idx]) / fwhm


def _longest_usable_run(values: np.ndarray, threshold: float) -> tuple[int, int]:
    """Return half-open bounds of the longest contiguous ``values >= threshold`` run.

    Args:
        values: 1-D array (here: per-bin stimulus magnitudes).
        threshold: Inclusive lower bound a value must meet to count as usable.

    Returns:
        ``(lo, hi)`` such that ``values[lo:hi]`` is the longest contiguous
        block of indices all meeting ``threshold``.  ``(0, 0)`` when no value
        meets the threshold.
    """
    idx = np.flatnonzero(values >= threshold)
    if idx.size == 0:
        return 0, 0
    # Group boundaries: positions in `idx` where consecutive indices jump by >1.
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [idx.size]))
    k = int(np.argmax(stops - starts))
    return int(idx[starts[k]]), int(idx[stops[k] - 1]) + 1


def _fft_bins(n: int) -> str:
    """Return a count of FFT bins with the noun in the right number.

    Args:
        n: The number of bins.

    Returns:
        For example ``"1 FFT bin"`` or ``"6 FFT bins"``.
    """
    return f"{n} FFT bin" if n == 1 else f"{n} FFT bins"


def _prepare_impedance_window(
    time: np.ndarray,
    voltage: np.ndarray,
    injected_current: np.ndarray,
    stim_start_ms: float,
    stim_end_ms: float,
    f_start: float,
    f_end: float,
) -> _PreparedWindow:
    """Check the chirp inputs and extract the window to analyze.

    Runs the checks that need no FFT (matching lengths, finite values, a
    rising band, a long enough chirp, and a spike-free segment long enough to
    measure) and returns the windowed traces: the full chirp window when the
    response has no spikes, or else its longest spike-free sub-window.

    Args:
        time: Time axis in ms.
        voltage: Membrane voltage response in mV.
        injected_current: Injected chirp current in µA/cm².
        stim_start_ms: Start of the chirp stimulus window in ms.
        stim_end_ms: End of the chirp stimulus window in ms.
        f_start: Starting frequency of the chirp sweep in Hz.
        f_end: Ending frequency of the chirp sweep in Hz.

    Returns:
        ``(t_win, v_win, i_win, analyzed_window_ms)``, where
        ``analyzed_window_ms`` is ``None`` for the full chirp window or the
        duration in ms of the spike-free sub-window.

    Raises:
        ValueError: If the traces differ in length or have non-finite values,
            the band does not rise from a nonnegative start, the chirp is
            shorter than :data:`_MIN_WINDOW_MS` or holds fewer than four
            samples, or the response has no spike-free segment of at least
            :data:`_MIN_WINDOW_MS`.
    """
    t = np.asarray(time, dtype=float)
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(injected_current, dtype=float)
    if v.shape != t.shape or i.shape != t.shape:
        raise ValueError("The time, voltage and current traces differ in length.")
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(i))):
        raise ValueError("The voltage or current trace has NaN or infinite values.")
    if f_end <= f_start or f_start < 0.0:
        raise ValueError(
            f"The chirp sweeps from {f_start:g} Hz to {f_end:g} Hz; an impedance "
            "profile needs an end frequency above a start frequency of at least "
            "0 Hz."
        )
    window_ms = stim_end_ms - stim_start_ms
    if window_ms < _MIN_WINDOW_MS:
        raise ValueError(
            f"The chirp lasts {window_ms:g} ms; an impedance profile needs at "
            f"least {_MIN_WINDOW_MS:g} ms of chirp to resolve its spectrum."
        )
    mask = (t >= stim_start_ms) & (t < stim_end_ms)
    n_samples = int(mask.sum())
    if n_samples < 4:
        raise ValueError(f"The chirp window holds only {n_samples} samples.")
    t_win, v_win, i_win = t[mask], v[mask], i[mask]

    # longest_subthreshold_run returns (0, N) when the window has no spikes, so
    # a single call covers both "subthreshold throughout" and "fall back to the
    # widest spike-free segment" — no separate is_subthreshold check needed.
    run = longest_subthreshold_run(t_win, v_win)
    if run is None:
        raise ValueError(
            "The cell fires throughout the chirp, leaving no spike-free segment "
            "to measure; reduce the amplitude or apply a hyperpolarizing holding "
            "current (DC offset)."
        )
    lo, hi = run
    if (lo, hi) == (0, t_win.size):
        return t_win, v_win, i_win, None
    span = float(t_win[hi - 1] - t_win[lo])
    if span < _MIN_WINDOW_MS:
        raise ValueError(
            f"The longest spike-free segment of the chirp lasts {span:.1f} ms; an "
            f"impedance profile needs at least {_MIN_WINDOW_MS:g} ms, so reduce "
            "the amplitude or apply a hyperpolarizing holding current (DC offset)."
        )
    return t_win[lo:hi], v_win[lo:hi], i_win[lo:hi], span


def analyze_impedance(run: ClampRun) -> ImpedanceProfile:
    """Compute the membrane impedance profile of a chirp current-clamp run.

    Reads the chirp's window, its swept band ``[f_start, f_end]`` and the
    neuron's membrane area from the run, and analyzes its one sweep.  The
    DC component is removed from the voltage and the injected current, the
    real FFT of each is taken (``numpy.fft.rfft``), and
    ``Z(f) = V̂(f) / Î(f)`` is formed over the band, keeping only the longest
    contiguous run of FFT bins where the chirp has usable spectral power.  The
    result holds the magnitude and phase spectra, the band-maximum impedance
    and, when a genuine resonance is present, the resonance frequency and
    quality factor.  A genuine resonance requires an interior ``|Z|`` maximum
    that clears the prominence margin over the low-frequency reference and has
    a half-power (−3 dB) width that is both bracketable inside the band and at
    least one FFT bin wide; ``resonance_frequency``, ``peak_impedance`` and
    ``quality_factor`` are otherwise all ``None``.  When the neuron declares
    its membrane area, the absolute MΩ values are given too.

    Membrane impedance is a linear, small-signal quantity, so spike transients
    are excluded: when the chirp's response contains spikes the analysis uses
    the longest contiguous spike-free sub-window.  A linear chirp's frequency
    changes with time, so the profile then covers only a sub-band of
    ``[f_start, f_end]``, and :attr:`ImpedanceProfile.analyzed_window_ms` gives
    the sub-window's duration.

    Example::

        neuron = neuroclamp.NEURON_PRESETS[CA1_PYRAMIDAL]()
        protocol = neuroclamp.build_protocol_from_preset(
            FREQUENCY_RESPONSE, CA1_PYRAMIDAL
        )
        results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
        run = neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)
        profile = neuroclamp.analyze_impedance(run)

    Args:
        run: A current-clamp Chirp run.

    Returns:
        The impedance profile.

    Raises:
        ValueError: If the run's protocol is not a Chirp protocol; the
            chirp's end frequency is not above its start; the chirp lasts less
            than 50 ms; the voltage or current trace has NaN or infinite
            values; the cell fires throughout the chirp, leaving no spike-free
            segment of at least 50 ms; the chirp injects no varying current in
            its band; or too few FFT bins in the band carry chirp power.
    """
    _require_protocol(run, ChirpProtocol, "An impedance profile")
    protocol = cast(ChirpProtocol, run.protocol)
    stim_start_ms, stim_end_ms = protocol.stimulus_window_ms
    result = run.results[0]
    return _impedance_profile(
        result["time"],
        result["voltage"],
        protocol.stimulus[0],
        stim_start_ms,
        stim_end_ms,
        protocol.start_frequency,
        protocol.end_frequency,
        run.neuron.area_cm2,
    )


def _impedance_profile(
    time: np.ndarray,
    voltage: np.ndarray,
    injected_current: np.ndarray,
    stim_start_ms: float,
    stim_end_ms: float,
    f_start: float,
    f_end: float,
    area_cm2: float | None = None,
) -> ImpedanceProfile:
    """Compute the impedance profile of chirp traces.

    This is the array-level computation behind :func:`analyze_impedance`; see
    that function for the method.

    Args:
        time: Time axis in ms, assumed uniformly sampled (the FFT frequency
            axis is derived from the mean sample interval).
        voltage: Membrane voltage response in mV.
        injected_current: Injected chirp current in µA/cm².
        stim_start_ms: Start of the chirp stimulus window in ms.
        stim_end_ms: End of the chirp stimulus window in ms.
        f_start: Starting frequency of the chirp sweep in Hz.
        f_end: Ending frequency of the chirp sweep in Hz.
        area_cm2: Membrane surface area in cm², or ``None``.  When given, the
            absolute MΩ values (``magnitude_mohm``, ``max_impedance_mohm``,
            ``peak_impedance_mohm``) are populated.

    Returns:
        The impedance profile.

    Raises:
        ValueError: For each failure of :func:`_prepare_impedance_window`; if
            the time axis does not increase; if fewer than
            :data:`_MIN_BAND_BINS` FFT bins fall in the band; if the stimulus
            has no power in the band; or if fewer than :data:`_MIN_BAND_BINS`
            contiguous bins carry usable stimulus power.
    """
    t_win, v_win, i_win, analyzed_window_ms = _prepare_impedance_window(
        time, voltage, injected_current, stim_start_ms, stim_end_ms, f_start, f_end
    )

    dt_ms = float(np.mean(np.diff(t_win)))
    if dt_ms <= 0.0:
        raise ValueError("The time axis does not increase.")
    fs_hz = 1000.0 / dt_ms

    # Remove the DC component from both signals before transforming.  No
    # additional taper is applied: a linear chirp already starts at zero
    # phase, and its magnitude spectrum is approximately flat across the swept
    # band, so a Hann (or similar) window is counter-productive here — it
    # heavily attenuates the chirp's low- and high-frequency content (which
    # lives in its first and last cycles) and inflates the band-edge impedance
    # estimate where the windowed stimulus energy collapses toward zero.
    v_d = v_win - v_win.mean()
    i_d = i_win - i_win.mean()
    n = v_d.size

    v_fft = np.fft.rfft(v_d)
    i_fft = np.fft.rfft(i_d)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)

    band = (freqs >= f_start) & (freqs <= f_end)
    n_band = int(band.sum())
    if n_band < _MIN_BAND_BINS:
        if analyzed_window_ms is None:
            segment = "chirp"
            remedy = "lengthen the chirp or widen its band"
        else:
            segment = f"{analyzed_window_ms:.0f} ms spike-free segment"
            remedy = (
                "reduce the amplitude or apply a hyperpolarizing holding current "
                "(DC offset) to lengthen the spike-free segment"
            )
        raise ValueError(
            f"The {segment} gives only {_fft_bins(n_band)} between {f_start:g} "
            f"and {f_end:g} Hz; an impedance profile needs at least "
            f"{_MIN_BAND_BINS}, so {remedy}."
        )
    fb = freqs[band]
    v_band = v_fft[band]
    i_band = i_fft[band]

    i_mag = np.abs(i_band)
    i_max = float(np.max(i_mag))
    if i_max <= 0.0:
        raise ValueError(
            f"The chirp injects no varying current between {f_start:g} and "
            f"{f_end:g} Hz, so it has no impedance profile; set a nonzero amplitude."
        )
    # Keep only the longest contiguous run of bins with usable stimulus power so
    # that dividing by a near-zero stimulus cannot inflate the band-edge
    # estimate or spike it at an interior dropout.
    lo, hi = _longest_usable_run(i_mag, _MIN_STIM_FRAC * i_max)
    if hi - lo < _MIN_BAND_BINS:
        raise ValueError(
            f"Only {_fft_bins(hi - lo)} in a row between {f_start:g} and "
            f"{f_end:g} Hz carry enough chirp power; an impedance profile needs "
            f"at least {_MIN_BAND_BINS}."
        )
    fb = fb[lo:hi]
    v_band = v_band[lo:hi]
    i_band = i_band[lo:hi]

    z = v_band / i_band
    mag = np.abs(z)
    phase_deg = np.degrees(np.angle(z))

    max_impedance = float(np.max(mag))
    peak_idx = int(np.argmax(mag))
    # Reference the low-frequency end with a small average to be robust to
    # spectral leakage in the first bin.
    low_ref = float(np.mean(mag[: min(3, mag.size)]))
    # A resonance is reported only when the interior |Z| peak both clears the
    # prominence margin and has a measurable -3 dB width, so that f_R, the peak
    # impedance, and Q always populate (or blank) together — a "resonance" with
    # no bracketable half-power bandwidth is just measurement ripple on an
    # otherwise monotone passive response.
    peak_prominent = 0 < peak_idx < mag.size - 1 and float(mag[peak_idx]) > low_ref * (
        1.0 + _RESONANCE_REL_MARGIN
    )
    q = _quality_factor(fb, mag, peak_idx) if peak_prominent else None
    if q is not None:
        # The resonance peak is the band maximum (peak_idx == argmax(mag)), so
        # peak_impedance == max_impedance here; keep both for callers that want
        # the resonance-specific value to be None when there is no resonance.
        resonance_frequency: float | None = float(fb[peak_idx])
        peak_impedance: float | None = max_impedance
        quality_factor: float | None = q
    else:
        resonance_frequency = None
        peak_impedance = None
        quality_factor = None

    if area_cm2 is not None and area_cm2 > 0.0:
        # Per the density_to_absolute_r_in derivation: kΩ·cm² / area / 1000 = MΩ.
        magnitude_mohm: list[float] | None = [float(m) / area_cm2 / 1000.0 for m in mag]
    else:
        magnitude_mohm = None
    max_impedance_mohm = density_to_absolute_r_in(max_impedance, area_cm2)
    peak_impedance_mohm = (
        density_to_absolute_r_in(peak_impedance, area_cm2)
        if peak_impedance is not None
        else None
    )

    return ImpedanceProfile(
        frequencies=fb.tolist(),
        magnitude=mag.tolist(),
        phase=phase_deg.tolist(),
        max_impedance=max_impedance,
        resonance_frequency=resonance_frequency,
        peak_impedance=peak_impedance,
        quality_factor=quality_factor,
        magnitude_mohm=magnitude_mohm,
        max_impedance_mohm=max_impedance_mohm,
        peak_impedance_mohm=peak_impedance_mohm,
        area_cm2=area_cm2,
        f_start=float(f_start),
        f_end=float(f_end),
        analyzed_window_ms=analyzed_window_ms,
    )
