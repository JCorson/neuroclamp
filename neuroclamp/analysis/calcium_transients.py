"""Calcium transient detection and metric extraction.

Provides :func:`analyze_calcium_transients` for extracting peak [Ca²⁺]ᵢ,
time-to-peak, and decay time constant from an intracellular calcium
concentration trace, and :func:`analyze_calcium_transients_from_result` as
a convenience wrapper for :class:`~neuroclamp.clamp_simulations.SimulationResult`
structured arrays.

The internal Ca²⁺ concentration in :class:`~neuroclamp.calcium.CalciumDynamics`
is stored in mM.  The analysis functions in this module accept input in mM
and report all output values in µM, matching the convention used in
calcium-imaging experiments.

Data classes:
    CalciumTransient: Per-transient measurement record.
    CalciumTransientAnalysisResult: Aggregated calcium-transient analysis.
"""

# Needed so that the SimulationResult annotation in the *_from_result wrapper
# is not evaluated eagerly at import time — SimulationResult is only imported
# under TYPE_CHECKING to avoid a circular dependency.
from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from neuroclamp.analysis._units import MS, UM, UNITLESS

if TYPE_CHECKING:
    from neuroclamp.clamp_simulations import SimulationResult

logger = logging.getLogger(__name__)

#: Conversion factor from mM to µM.
_MM_TO_UM: float = 1000.0

#: Default prominence for peak detection in µM.  At rest, [Ca²⁺]ᵢ is typically
#: 0.05–0.1 µM; AP-evoked transients reach 0.3–2 µM.  A 0.05 µM prominence
#: rejects baseline noise and slow drift while accepting genuine transients.
_DEFAULT_PROMINENCE_UM: float = 0.05

#: Default minimum separation between transients in ms.
_DEFAULT_MIN_SEPARATION_MS: float = 5.0

#: Default initial guess for the decay time constant (ms).
_TAU_INITIAL_GUESS_MS: float = 50.0

#: Upper bound on plausible calcium decay τ values in ms.  Single-compartment
#: somatic Ca²⁺ transients in our presets have τ in the tens-to-hundreds of ms
#: range; a 5 s ceiling is well above any biologically meaningful decay time
#: constant for the dynamics modeled here.  Without this bound, ``curve_fit``
#: can return a runaway τ when the post-peak window is too short to constrain
#: the decay (the optimizer wanders toward τ → ∞, which makes the exponential
#: term ≈ 1 and the model degenerates to a constant).  When the fit lands at
#: this bound :func:`_fit_decay` treats the fit as failed and the 1/e fallback
#: takes over.
_MAX_PLAUSIBLE_TAU_MS: float = 5000.0

#: Lower bound on the fitted decay τ in ms, which keeps ``curve_fit`` away from
#: τ = 0.  :func:`_fit_decay` applies the stricter resolution limit below.
_MIN_TAU_MS: float = 1e-3

#: Shortest decay τ, in sampling intervals, that the data can resolve.  A fit
#: or 1/e crossing below this means the trace fell to the asymptote within a
#: sample or two (a step, or a noise spike), not that it decayed measurably;
#: :func:`_fit_decay` then reports no τ.  AP-evoked Ca²⁺ transients decay over
#: tens of ms, far above this limit at the sampling rates used here.
_MIN_RESOLVED_TAU_SAMPLES: float = 3.0

#: Maximum decay-fit window (ms).  Caps the fit window so that very long
#: traces with slow drift do not distort the single-exponential fit.
_MAX_DECAY_WINDOW_MS: float = 500.0

#: Minimum number of samples required to attempt a decay fit.
_MIN_DECAY_SAMPLES: int = 5

#: Shortest decay window, in multiples of the fitted τ, from which a τ is
#: reported.  Over a shorter window τ and the asymptote trade off against
#: each other, and a model that is slightly wrong (ongoing influx, a second
#: decay component) can fit with a τ that is far off.  A transient followed
#: closely by another, or clipped by the end of the trace, therefore reports
#: no τ.
_MIN_DECAY_WINDOW_TAUS: float = 1.0

#: Largest relative standard error of the fitted τ, from the fit covariance,
#: for which τ is reported.  It rejects fits in which τ is poorly pinned
#: down by the data.  On simulated traces, which have no noise, a single
#: exponential that is the right model fits with an error far below this,
#: and a wrong one fits with a larger error even when its residual is small.
#: On a noisy recording the error also grows with the noise, so coarsely
#: sampled or noisy recordings report τ less often.
_MAX_TAU_RELATIVE_SE: float = 0.002

#: Largest RMS residual of the decay fit, as a fraction of the fitted
#: exponential amplitude, for which the fit is accepted.  Single-exponential
#: Ca²⁺ decays fit to within a few percent; a larger misfit means the window
#: holds something else (ongoing influx, oscillation, another transient), and
#: τ is not reported.
_MAX_DECAY_FIT_RMS_FRACTION: float = 0.1

#: Onset is defined as the first sample (walking back from the peak) that
#: falls below baseline + this fraction of the peak-to-baseline amplitude.
_ONSET_AMPLITUDE_FRACTION: float = 0.1

#: Window (ms) ending at the trough before a transient, used to tell a
#: resting baseline from an earlier transient's tail and to average it.
_BASELINE_WINDOW_MS: float = 10.0

#: Fewest samples in the baseline window for a line fit; with fewer, the
#: trough sample is the baseline.
_MIN_BASELINE_FIT_SAMPLES: int = 3

#: Largest change of a straight line across the baseline window, as a
#: fraction of the rise from trough to peak, for the baseline to count as
#: resting (flat).
_MAX_RESTING_BASELINE_CHANGE: float = 0.05

#: Fraction of the trace used as the global pre-stimulus baseline.
_GLOBAL_BASELINE_FRACTION: float = 0.05


@dataclasses.dataclass(frozen=True)
class CalciumTransient:
    """Metrics for a single detected calcium transient.

    Attributes:
        index: Zero-based transient number within the trace.
        onset_time: Time at which the rise from baseline begins (ms).
        peak_time: Time of peak [Ca²⁺]ᵢ (ms).
        peak_concentration: Peak [Ca²⁺]ᵢ (µM).
        baseline_concentration: Per-transient baseline [Ca²⁺]ᵢ (µM): the
            trough just before the rise, found after the previous
            transient's peak.  When the 10 ms leading into the trough are
            flat (a resting baseline), it is their mean.
        amplitude: ``peak_concentration - baseline_concentration`` (µM);
            always positive.
        time_to_peak: Duration from onset to peak (ms).
        decay_tau: Decay time constant (ms) from a single-exponential fit,
            with a free asymptote, to the decay from the peak to the trough
            before the next transient (or the end of the trace), or the
            1/e-crossing estimate when the fit fails.  ``None`` when both
            fail, or when the fit is unreliable: the decay lasts less than
            one time constant (the next transient follows too closely, or
            the trace ends), it is not a single exponential, or the data
            do not pin τ down.
        decay_fit_converged: ``True`` only when the fitted τ is reported;
            ``False`` when a fallback estimate (or ``None``) is reported.
    """

    index: int = dataclasses.field(metadata=UNITLESS)
    onset_time: float = dataclasses.field(metadata=MS)
    peak_time: float = dataclasses.field(metadata=MS)
    peak_concentration: float = dataclasses.field(metadata=UM)
    baseline_concentration: float = dataclasses.field(metadata=UM)
    amplitude: float = dataclasses.field(metadata=UM)
    time_to_peak: float = dataclasses.field(metadata=MS)
    decay_tau: float | None = dataclasses.field(metadata=MS)
    decay_fit_converged: bool


@dataclasses.dataclass(frozen=True)
class CalciumTransientAnalysisResult:
    """Complete calcium-transient analysis of a [Ca²⁺]ᵢ trace.

    Attributes:
        transient_count: Number of detected transients.
        transients: Per-transient metrics.
        baseline_concentration: Global pre-stimulus mean [Ca²⁺]ᵢ (µM), or
            ``None`` when the trace is empty.
        mean_peak_concentration: Mean peak [Ca²⁺]ᵢ across detected transients
            (µM), or ``None`` when no transients were detected.
        mean_time_to_peak: Mean time-to-peak across detected transients (ms),
            or ``None`` when no transients were detected.
        mean_decay_tau: Mean decay τ across transients whose ``decay_tau`` is
            not ``None`` (ms), including 1/e-crossing estimates; ``None`` when
            no transient yielded a τ.
        mean_amplitude: Mean ``peak - baseline`` across transients (µM), or
            ``None`` when no transients were detected.
    """

    transient_count: int = dataclasses.field(metadata=UNITLESS)
    transients: list[CalciumTransient]
    baseline_concentration: float | None = dataclasses.field(metadata=UM)
    mean_peak_concentration: float | None = dataclasses.field(metadata=UM)
    mean_time_to_peak: float | None = dataclasses.field(metadata=MS)
    mean_decay_tau: float | None = dataclasses.field(metadata=MS)
    mean_amplitude: float | None = dataclasses.field(metadata=UM)


def _decay_model(t: np.ndarray, a: float, tau: float, baseline: float) -> np.ndarray:
    """Single-exponential model for the falling phase of a calcium transient.

    Models the decay as ``[Ca](t) = a · exp(-t / tau) + baseline`` where
    ``t`` is time measured from the peak.

    Args:
        t: Time array relative to the peak (ms).
        a: Amplitude of the exponential component (µM); equals
            ``peak - baseline`` at ``t = 0``, where ``baseline`` is the
            asymptote.
        tau: Decay time constant (ms); must be positive.
        baseline: Asymptotic [Ca²⁺]ᵢ (µM).

    Returns:
        Predicted [Ca²⁺]ᵢ array in µM.
    """
    return a * np.exp(-t / tau) + baseline


def _decay_model_jac(
    t: np.ndarray, a: float, tau: float, baseline: float
) -> np.ndarray:
    """Evaluate the Jacobian of :func:`_decay_model` with respect to its parameters.

    Args:
        t: Time array relative to the peak (ms).
        a: Amplitude of the exponential component (µM).
        tau: Decay time constant (ms); must be positive.
        baseline: Asymptotic [Ca²⁺]ᵢ (µM); unused, present to match the model
            signature that ``curve_fit`` passes to the Jacobian.

    Returns:
        An array of shape ``(t.size, 3)`` holding the partial derivatives
        with respect to ``[a, tau, baseline]`` at each time point.
    """
    e = np.exp(-t / tau)
    jac = np.empty((t.size, 3))
    jac[:, 0] = e
    jac[:, 1] = a * e * t / (tau * tau)
    jac[:, 2] = 1.0
    return jac


def _covers_decay(t_decay: np.ndarray, tau: float) -> bool:
    """Report whether a decay window is long enough to resolve ``tau``.

    Args:
        t_decay: Time array for the decay window relative to the peak (ms).
        tau: Estimated decay time constant (ms).

    Returns:
        ``True`` when the window, from the peak to its last sample, lasts at
        least :data:`_MIN_DECAY_WINDOW_TAUS` time constants.
    """
    return float(t_decay[-1]) >= _MIN_DECAY_WINDOW_TAUS * tau


def _fallback_tau(
    t_decay: np.ndarray,
    ca_decay_uM: np.ndarray,
    peak_uM: float,
    baseline_uM: float,
) -> float | None:
    """Estimate τ from the 1/e-deflection crossing when curve_fit fails.

    Returns the time at which the trace has decayed to
    ``baseline + (1/e) · (peak - baseline)`` measured from the peak.

    Args:
        t_decay: Time array for the decay window relative to the peak (ms).
        ca_decay_uM: [Ca²⁺]ᵢ array for the decay window (µM).
        peak_uM: Peak [Ca²⁺]ᵢ (µM).
        baseline_uM: Per-transient baseline [Ca²⁺]ᵢ (µM).

    Returns:
        Estimated decay τ in ms, or ``None`` when the trace never reaches
        the 1/e level within the window.
    """
    amplitude = peak_uM - baseline_uM
    if amplitude <= 0.0:
        return None

    target = baseline_uM + amplitude / np.e
    crossings = np.where(ca_decay_uM <= target)[0]
    if len(crossings) == 0:
        return None
    return float(t_decay[crossings[0]])


@dataclasses.dataclass(frozen=True)
class _ExponentialFit:
    """Result of one single-exponential decay fit.

    Attributes:
        tau: Fitted decay τ (ms).
        rms_fraction: RMS residual as a fraction of the fitted amplitude.
        tau_relative_se: Standard error of τ from the fit covariance, as a
            fraction of τ.
    """

    tau: float
    rms_fraction: float
    tau_relative_se: float


def _fit_exponential(
    t_decay: np.ndarray,
    ca_decay_uM: np.ndarray,
    peak_uM: float,
) -> _ExponentialFit:
    """Fit ``a · exp(-t / τ) + c`` to a decay window with the asymptote free.

    The asymptote ``c`` is bounded to ``[min(0, min(ca)), peak]``.  An upper
    bound at the window's minimum would bias noisy fits, because noise pulls
    the minimum below the true asymptote.

    Args:
        t_decay: Time array for the decay window relative to the peak (ms).
        ca_decay_uM: [Ca²⁺]ᵢ array for the decay window (µM).
        peak_uM: Peak [Ca²⁺]ᵢ (µM).

    Returns:
        The fitted τ with its RMS misfit and relative standard error.

    Raises:
        RuntimeError: When the fit fails, the amplitude collapses to zero, or
            τ is not finite or reaches the plausibility ceiling.
        ValueError: When ``curve_fit`` rejects its inputs.
    """
    ca_min = float(np.min(ca_decay_uM))
    popt, pcov = curve_fit(
        _decay_model,
        t_decay,
        ca_decay_uM,
        p0=[max(peak_uM - ca_min, 0.0), _TAU_INITIAL_GUESS_MS, ca_min],
        bounds=(
            [0.0, _MIN_TAU_MS, min(0.0, ca_min)],
            [np.inf, _MAX_PLAUSIBLE_TAU_MS, peak_uM],
        ),
        jac=_decay_model_jac,
        maxfev=5000,
    )
    a_fit = float(popt[0])
    if a_fit <= 0.0:
        raise RuntimeError("curve_fit amplitude collapsed to zero — τ is unconstrained")
    tau = float(popt[1])
    if tau <= 0.0 or not np.isfinite(tau):
        raise RuntimeError("Non-positive or non-finite tau from curve_fit")
    # At the upper bound the data could not constrain τ — typically because
    # the window is much shorter than the true decay time constant.
    if tau >= _MAX_PLAUSIBLE_TAU_MS * 0.99:
        raise RuntimeError(
            f"curve_fit tau={tau:.1f} ms hit the plausibility ceiling — "
            "decay window too short to constrain τ"
        )
    residual = ca_decay_uM - _decay_model(t_decay, *popt)
    return _ExponentialFit(
        tau=tau,
        rms_fraction=float(np.sqrt(np.mean(residual**2))) / a_fit,
        tau_relative_se=float(np.sqrt(pcov[1, 1])) / tau,
    )


def _accept_fit(fit: _ExponentialFit, t_decay: np.ndarray) -> bool:
    """Decide whether a fitted τ is reliable enough to report.

    Args:
        fit: The exponential fit.
        t_decay: Time array for the decay window relative to the peak (ms).

    Returns:
        ``True`` when the fit's RMS misfit and the relative standard error of
        τ are within :data:`_MAX_DECAY_FIT_RMS_FRACTION` and
        :data:`_MAX_TAU_RELATIVE_SE`, and the window covers
        :data:`_MIN_DECAY_WINDOW_TAUS` time constants.
    """
    accepted = (
        fit.rms_fraction <= _MAX_DECAY_FIT_RMS_FRACTION
        and fit.tau_relative_se <= _MAX_TAU_RELATIVE_SE
        and _covers_decay(t_decay, fit.tau)
    )
    if not accepted:
        logger.debug(
            "Calcium decay fit rejected: tau=%.2f ms, window %.2f ms, "
            "RMS misfit %.4f, relative SE %.4f",
            fit.tau,
            float(t_decay[-1]),
            fit.rms_fraction,
            fit.tau_relative_se,
        )
    return accepted


def _fit_decay(
    t_decay: np.ndarray,
    ca_decay_uM: np.ndarray,
    peak_uM: float,
    baseline_uM: float,
) -> tuple[float | None, bool]:
    """Fit a single-exponential decay to the falling phase of a transient.

    The model ``a · exp(-t / τ) + c`` is fitted with the asymptote ``c``
    free.  Inside a spike train the decay after a peak heads toward the
    level the whole train is relaxing to, which can sit far below the trough
    before the next transient, so the asymptote cannot be pinned to the
    transient's own baseline.  For Ca²⁺ transients that sum linearly with a
    common τ, the decay after any peak is exactly this model, whatever came
    before.  Nor can the asymptote be assumed to be the resting level after
    a single event: during a depolarizing step Ca²⁺ relaxes toward a raised
    plateau.

    The τ is reported only when the fit's RMS residual is at most
    :data:`_MAX_DECAY_FIT_RMS_FRACTION` of the fitted amplitude, the relative
    standard error of τ is at most :data:`_MAX_TAU_RELATIVE_SE`, and the
    window lasts at least :data:`_MIN_DECAY_WINDOW_TAUS` time constants.

    Args:
        t_decay: Time array for the decay window relative to the peak (ms).
        ca_decay_uM: [Ca²⁺]ᵢ array for the decay window (µM).
        peak_uM: Peak [Ca²⁺]ᵢ (µM).
        baseline_uM: Per-transient baseline [Ca²⁺]ᵢ (µM).  No τ is reported
            when the peak is not above it, and it is the reference level of
            the 1/e fallback estimate.

    Returns:
        Tuple ``(tau, converged)`` where ``tau`` is the decay τ in ms (or
        ``None`` when the fit is unreliable, when the fit fails and so does
        the 1/e fallback, when ``peak_uM`` is not above ``baseline_uM``, or
        when the decay is shorter than :data:`_MIN_RESOLVED_TAU_SAMPLES`
        sampling intervals) and ``converged`` is ``True`` only when the
        fitted τ is reported.
    """
    # With no rise above the baseline there is no decay to fit: at zero
    # amplitude τ has no effect on the residual and is unconstrained.
    if peak_uM - baseline_uM <= 0.0 or len(t_decay) < 2:
        return None, False

    min_resolved_tau_ms = _MIN_RESOLVED_TAU_SAMPLES * float(np.median(np.diff(t_decay)))

    def resolved_fallback() -> float | None:
        """Return the 1/e-crossing τ when it is resolved and covered, else ``None``.

        A τ below the resolution limit means the trace fell to the asymptote
        within a sample or two, and a window shorter than
        :data:`_MIN_DECAY_WINDOW_TAUS` crossings cannot tell the crossing
        from the asymptote.

        Returns:
            The fallback τ in ms, or ``None``.
        """
        fallback = _fallback_tau(t_decay, ca_decay_uM, peak_uM, baseline_uM)
        if (
            fallback is None
            or fallback < min_resolved_tau_ms
            or not _covers_decay(t_decay, fallback)
        ):
            return None
        return fallback

    if len(t_decay) < _MIN_DECAY_SAMPLES:
        return resolved_fallback(), False

    try:
        fit = _fit_exponential(t_decay, ca_decay_uM, peak_uM)
    except (RuntimeError, ValueError) as exc:
        logger.debug("Calcium decay exponential fit failed: %s", exc)
        return resolved_fallback(), False

    # Too short a τ means the trace fell to the asymptote within a few
    # samples, a step or a noise spike; the 1/e crossing would be just as
    # unresolved, so report no τ.
    if fit.tau < min_resolved_tau_ms:
        logger.debug(
            "Calcium decay tau=%.4f ms is below the %.4f ms resolution limit",
            fit.tau,
            min_resolved_tau_ms,
        )
        return None, False
    # An unreliable fit leaves no better estimate: the 1/e crossing would sit
    # in the same window.
    if not _accept_fit(fit, t_decay):
        return None, False
    return fit.tau, True


def _decay_window_end(
    ca_uM: np.ndarray,
    peak_idx: int,
    next_peak_idx: int | None,
    max_decay_samples: int,
) -> int:
    """Return the exclusive end index of a transient's decay-fit window.

    The window ends at the trough before the next transient, so the next
    transient's rise never enters the fit, or at the end of the trace for the
    last transient.  It is capped at ``max_decay_samples`` after the peak.

    Args:
        ca_uM: [Ca²⁺]ᵢ array (µM).
        peak_idx: Index of the transient's peak.
        next_peak_idx: Index of the next transient's peak, or ``None`` for
            the last transient.
        max_decay_samples: Largest window length in samples.

    Returns:
        Exclusive end index of the decay window; the window includes the
        trough.
    """
    n = len(ca_uM)
    if next_peak_idx is None:
        end = n
    else:
        trough_offset = int(np.argmin(ca_uM[peak_idx : next_peak_idx + 1]))
        end = peak_idx + trough_offset + 1
    return min(end, peak_idx + max_decay_samples, n)


def _find_onset(
    ca_uM: np.ndarray,
    peak_idx: int,
    baseline_uM: float,
    search_floor_idx: int,
) -> int:
    """Walk backward from ``peak_idx`` to locate the rise onset.

    The onset is the first index (searching backward) at which the trace
    falls below ``baseline + _ONSET_AMPLITUDE_FRACTION · (peak - baseline)``.

    Args:
        ca_uM: [Ca²⁺]ᵢ array (µM).
        peak_idx: Index of the peak.
        baseline_uM: Per-transient baseline (µM).
        search_floor_idx: Smallest index allowed for the onset (inclusive);
            the search will not walk further back than this.

    Returns:
        Index of the rise onset.  Falls back to ``search_floor_idx`` when no
        sample below the threshold is found.
    """
    peak_uM = float(ca_uM[peak_idx])
    threshold = baseline_uM + _ONSET_AMPLITUDE_FRACTION * (peak_uM - baseline_uM)
    for i in range(peak_idx, search_floor_idx - 1, -1):
        if ca_uM[i] <= threshold:
            return i
    return search_floor_idx


def _baseline_before_peak(
    time: np.ndarray,
    ca_uM: np.ndarray,
    peak_idx: int,
    trough_search_start: int,
    window_floor: int,
    window_samples: int,
) -> tuple[float, int]:
    """Estimate the [Ca²⁺]ᵢ baseline a transient rises from, and its trough.

    The trough is the lowest sample between ``trough_search_start`` (the
    previous transient's peak, so the trough is the one just before this
    rise) and the peak.  In a spike train whose transients sum into a rising
    staircase, every transient is then measured from the trough just before
    it rather than from the baseline before the whole train.

    The window of up to ``window_samples`` samples ending at the trough,
    never reaching back past ``window_floor``, decides which level is the
    baseline.  When a straight line through it changes by at most
    :data:`_MAX_RESTING_BASELINE_CHANGE` of the rise from trough to peak, the
    transient rises from a resting baseline, and the window mean is the
    baseline, which averages out noise that would bias the trough sample
    low.  Otherwise the transient rises from an earlier transient's tail (or
    a drift), and the baseline is the trough sample: the peak-minus-trough
    measure for summing transients.  A line through a sloped window would
    misjudge a trough that rounds off as the next rise begins.

    Args:
        time: Time array (ms).
        ca_uM: [Ca²⁺]ᵢ array (µM).
        peak_idx: Index of the transient's peak.
        trough_search_start: First index searched for the trough.
        window_floor: Smallest index the baseline window may include.
        window_samples: Largest baseline window length in samples.

    Returns:
        Tuple ``(baseline_uM, trough_idx)``.
    """
    # The last sample at the minimum, so on a flat baseline the trough sits
    # just before the rise and the baseline window precedes it.
    search = ca_uM[trough_search_start : peak_idx + 1]
    trough_idx = trough_search_start + len(search) - 1 - int(np.argmin(search[::-1]))
    trough_uM = float(ca_uM[trough_idx])
    peak_uM = float(ca_uM[peak_idx])
    start = max(window_floor, trough_idx - window_samples + 1)
    if trough_idx + 1 - start < _MIN_BASELINE_FIT_SAMPLES:
        return trough_uM, trough_idx

    window = slice(start, trough_idx + 1)
    t_window = time[window]
    slope, _ = np.polyfit(t_window - time[trough_idx], ca_uM[window], 1)
    change_uM = abs(float(slope)) * float(t_window[-1] - t_window[0])
    if change_uM > _MAX_RESTING_BASELINE_CHANGE * (peak_uM - trough_uM):
        return trough_uM, trough_idx
    mean_uM = float(np.mean(ca_uM[window]))
    if mean_uM >= peak_uM:
        return trough_uM, trough_idx
    return mean_uM, trough_idx


def _empty_result(
    baseline_concentration: float | None = None,
) -> CalciumTransientAnalysisResult:
    """Return a result representing a trace with no detected transients.

    Args:
        baseline_concentration: Global pre-stimulus baseline (µM) when the
            trace was long enough to compute one; ``None`` otherwise.

    Returns:
        A :class:`CalciumTransientAnalysisResult` with ``transient_count`` of
        0 and all per-transient summary fields set to ``None``.
    """
    return CalciumTransientAnalysisResult(
        transient_count=0,
        transients=[],
        baseline_concentration=baseline_concentration,
        mean_peak_concentration=None,
        mean_time_to_peak=None,
        mean_decay_tau=None,
        mean_amplitude=None,
    )


def analyze_calcium_transients(
    time: np.ndarray,
    ca_i: np.ndarray,
    *,
    prominence_uM: float = _DEFAULT_PROMINENCE_UM,
    min_separation_ms: float = _DEFAULT_MIN_SEPARATION_MS,
    max_decay_window_ms: float = _MAX_DECAY_WINDOW_MS,
) -> CalciumTransientAnalysisResult:
    """Detect calcium transients and extract peak, time-to-peak, and decay τ.

    Transients are detected with :func:`scipy.signal.find_peaks` using a
    prominence criterion expressed in µM; this is robust to slow baseline
    drift and does not require an absolute height threshold.  For each
    detected peak the function finds the trough just before it (after the
    previous peak), takes it as the per-transient baseline (or the mean of
    the samples leading into it when they are flat), locates the rise onset
    between the trough and the peak, and fits a single-exponential decay to
    the falling phase using :func:`scipy.optimize.curve_fit`.  Each transient
    in a summing spike train is thereby measured from the trough just before
    it, not from the baseline before the whole train.

    The decay fit runs from the peak to the trough before the next transient,
    with a free asymptote, because inside a spike train the decay heads
    toward the level the whole train relaxes to rather than the transient's
    own baseline.  A decay τ is reported only when that window lasts at least
    one time constant, the decay is a single exponential, and the fit pins τ
    down, so a transient followed closely by another reports no τ, and so
    does the short decay after a single action potential or a voltage step.
    The measured τ equals the Ca²⁺ removal time constant only while Ca²⁺
    influx is steady or stopped; a shorter τ reflects changing influx, such
    as Ca²⁺ channels inactivating, not removal.

    Args:
        time: Time array in ms, shape ``(N,)``.
        ca_i: Intracellular [Ca²⁺] in **mM**, shape ``(N,)``, same length as
            ``time``.  Output values are reported in µM.
        prominence_uM: Minimum peak prominence in µM.  Defaults to 0.05 µM
            (50 nM), which sits well above typical resting fluctuations and
            below typical AP-evoked transient amplitudes.
        min_separation_ms: Minimum spacing between detected peaks in ms.
        max_decay_window_ms: Cap on the decay-fit window in ms.  A τ longer
            than this window is not reported.

    Returns:
        A :class:`CalciumTransientAnalysisResult` with per-transient and
        aggregate metrics in µM and ms.
    """
    time = np.asarray(time, dtype=float)
    ca_i = np.asarray(ca_i, dtype=float)
    n = len(time)

    if n < 2:
        return _empty_result()

    ca_uM = ca_i * _MM_TO_UM

    dt_arr = np.diff(time)
    dt_ms = float(np.median(dt_arr)) if len(dt_arr) > 0 else 0.0
    if dt_ms <= 0.0:
        return _empty_result()

    # --- Global baseline (pre-stimulus mean of the first _GLOBAL_BASELINE_FRACTION) ---
    baseline_samples = max(1, int(_GLOBAL_BASELINE_FRACTION * n))
    global_baseline_uM = float(np.mean(ca_uM[:baseline_samples]))

    # --- Detect peaks ---
    distance = max(1, int(round(min_separation_ms / dt_ms)))
    peak_indices, properties = find_peaks(
        ca_uM, prominence=prominence_uM, distance=distance
    )

    if len(peak_indices) == 0:
        return _empty_result(baseline_concentration=global_baseline_uM)

    # The first transient's trough is searched from its `find_peaks` left
    # base, the lowest point bounding its prominence; every later one's from
    # the previous peak, so it is measured from the trough just before it.
    first_left_base = int(properties["left_bases"][0])

    baseline_window_samples = max(1, int(round(_BASELINE_WINDOW_MS / dt_ms)))
    max_decay_samples = max(_MIN_DECAY_SAMPLES, int(round(max_decay_window_ms / dt_ms)))

    transients: list[CalciumTransient] = []

    for i, peak_idx in enumerate(peak_indices):
        peak_idx_int = int(peak_idx)
        peak_uM = float(ca_uM[peak_idx_int])
        prev_peak_idx = int(peak_indices[i - 1]) if i > 0 else None

        baseline_uM, trough_idx = _baseline_before_peak(
            time,
            ca_uM,
            peak_idx_int,
            trough_search_start=(
                first_left_base if prev_peak_idx is None else prev_peak_idx
            ),
            window_floor=0 if prev_peak_idx is None else prev_peak_idx,
            window_samples=baseline_window_samples,
        )

        # --- Onset (walk back from peak to first sample below threshold) ---
        onset_idx = _find_onset(ca_uM, peak_idx_int, baseline_uM, trough_idx)

        # --- Decay fit window: peak → trough before the next transient ---
        next_peak_idx = int(peak_indices[i + 1]) if i + 1 < len(peak_indices) else None
        decay_end_idx = _decay_window_end(
            ca_uM, peak_idx_int, next_peak_idx, max_decay_samples
        )

        decay_slice = slice(peak_idx_int, decay_end_idx)
        t_decay = time[decay_slice] - time[peak_idx_int]
        ca_decay_uM = ca_uM[decay_slice]

        decay_tau, fit_converged = _fit_decay(
            t_decay, ca_decay_uM, peak_uM, baseline_uM
        )

        peak_time = float(time[peak_idx_int])
        onset_time = float(time[onset_idx])

        transients.append(
            CalciumTransient(
                index=len(transients),
                onset_time=onset_time,
                peak_time=peak_time,
                peak_concentration=peak_uM,
                baseline_concentration=baseline_uM,
                amplitude=peak_uM - baseline_uM,
                time_to_peak=peak_time - onset_time,
                decay_tau=decay_tau,
                decay_fit_converged=fit_converged,
            )
        )

    mean_peak = float(np.mean([t.peak_concentration for t in transients]))
    mean_ttp = float(np.mean([t.time_to_peak for t in transients]))
    mean_amp = float(np.mean([t.amplitude for t in transients]))

    tau_values = [t.decay_tau for t in transients if t.decay_tau is not None]
    mean_tau: float | None = float(np.mean(tau_values)) if tau_values else None

    return CalciumTransientAnalysisResult(
        transient_count=len(transients),
        transients=transients,
        baseline_concentration=global_baseline_uM,
        mean_peak_concentration=mean_peak,
        mean_time_to_peak=mean_ttp,
        mean_decay_tau=mean_tau,
        mean_amplitude=mean_amp,
    )


def analyze_calcium_transients_from_result(
    result: SimulationResult,
    *,
    prominence_uM: float = _DEFAULT_PROMINENCE_UM,
    min_separation_ms: float = _DEFAULT_MIN_SEPARATION_MS,
    max_decay_window_ms: float = _MAX_DECAY_WINDOW_MS,
) -> CalciumTransientAnalysisResult | None:
    """Extract calcium transient metrics from a :class:`SimulationResult`.

    Convenience wrapper around :func:`analyze_calcium_transients` that pulls
    the ``"time"`` and ``"ca_i"`` fields from the structured array.  Returns
    ``None`` when ``ca_i`` is absent (i.e. calcium dynamics were not active
    during the simulation).

    Args:
        result: A structured NumPy array returned by
            :func:`~neuroclamp.simulate_current_clamp` or its voltage-clamp
            equivalents.
        prominence_uM: Minimum peak prominence in µM.
        min_separation_ms: Minimum spacing between detected peaks in ms.
        max_decay_window_ms: Cap on the decay-fit window in ms.  A τ longer
            than this window is not reported.

    Returns:
        A :class:`CalciumTransientAnalysisResult` when ``ca_i`` is present,
        otherwise ``None``.
    """
    field_names = result.dtype.names
    if field_names is None or "ca_i" not in field_names:
        return None

    return analyze_calcium_transients(
        result["time"],
        result["ca_i"],
        prominence_uM=prominence_uM,
        min_separation_ms=min_separation_ms,
        max_decay_window_ms=max_decay_window_ms,
    )
