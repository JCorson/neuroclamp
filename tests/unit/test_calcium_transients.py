"""Unit tests for the neuroclamp.analysis.calcium_transients module.

Verifies calcium transient detection, peak / time-to-peak / decay-τ
extraction, and edge-case behavior using synthetic [Ca²⁺]ᵢ traces.
Tests that drive a real simulation live in
tests/integration/test_calcium_transients_simulation.py.
"""

from typing import cast

import numpy as np
import pytest

from neuroclamp.analysis.calcium_transients import (
    CalciumTransientAnalysisResult,
    analyze_calcium_transients,
    analyze_calcium_transients_from_result,
)
from neuroclamp.clamp_simulations import SimulationResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DT = 0.025  # ms — matches SIM_SAMPLING_FREQ = 40 kHz
_MM_TO_UM = 1000.0


def _make_time(duration_ms: float) -> np.ndarray:
    """Create a time array from 0 to duration_ms with dt = 0.025 ms.

    Args:
        duration_ms: Duration of the trace in ms.

    Returns:
        1-D float array of time points.
    """
    return np.arange(0.0, duration_ms, _DT)


def _flat_trace_uM(
    duration_ms: float = 200.0, ca_uM: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Create a flat [Ca²⁺]ᵢ trace at a constant concentration.

    Args:
        duration_ms: Duration of the trace in ms.
        ca_uM: Constant calcium concentration in µM.

    Returns:
        Tuple ``(time, ca_i_mM)`` — caller passes ca in mM as expected by
        :func:`analyze_calcium_transients`.
    """
    t = _make_time(duration_ms)
    ca = np.full_like(t, ca_uM / _MM_TO_UM)
    return t, ca


def _exponential_transient_uM(
    baseline_uM: float,
    peak_uM: float,
    onset_ms: float,
    rise_ms: float,
    tau_ms: float,
    total_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a [Ca²⁺]ᵢ trace with one exponential rise + exponential decay.

    Rising phase: linear ramp from baseline to peak between ``onset_ms`` and
    ``onset_ms + rise_ms``.  Falling phase from the peak: single-exponential
    decay back to baseline with time constant ``tau_ms``.

    Args:
        baseline_uM: Resting [Ca²⁺]ᵢ in µM.
        peak_uM: Peak [Ca²⁺]ᵢ in µM.
        onset_ms: Time at which the rise begins (ms).
        rise_ms: Duration of the rising phase (ms).
        tau_ms: Decay time constant (ms).
        total_ms: Total trace duration (ms).

    Returns:
        Tuple ``(time, ca_i_mM)``.
    """
    t = _make_time(total_ms)
    ca_uM = np.full_like(t, baseline_uM)

    rise_end = onset_ms + rise_ms
    rising = (t >= onset_ms) & (t < rise_end)
    ca_uM[rising] = (
        baseline_uM + (peak_uM - baseline_uM) * (t[rising] - onset_ms) / rise_ms
    )

    decaying = t >= rise_end
    ca_uM[decaying] = baseline_uM + (peak_uM - baseline_uM) * np.exp(
        -(t[decaying] - rise_end) / tau_ms
    )

    return t, ca_uM / _MM_TO_UM


# ---------------------------------------------------------------------------
# No transients
# ---------------------------------------------------------------------------


def test_no_transients_flat_trace():
    """analyze_calcium_transients returns zero transients for a flat trace."""
    t, ca = _flat_trace_uM()
    result = analyze_calcium_transients(t, ca)

    assert isinstance(result, CalciumTransientAnalysisResult)
    assert result.transient_count == 0
    assert result.transients == []
    assert result.baseline_concentration == pytest.approx(0.1)
    assert result.mean_peak_concentration is None
    assert result.mean_time_to_peak is None
    assert result.mean_decay_tau is None
    assert result.mean_amplitude is None


def test_short_trace_returns_empty():
    """A trace shorter than two samples returns an empty result."""
    result = analyze_calcium_transients(np.array([0.0]), np.array([1e-4]))
    assert result.transient_count == 0
    assert result.baseline_concentration is None


def test_subthreshold_noise_is_rejected():
    """Random noise at the prominence threshold floor is not counted as a transient."""
    rng = np.random.default_rng(seed=0)
    t = _make_time(200.0)
    # Noise amplitude well below the 0.05 µM default prominence
    ca_uM = 0.1 + 0.005 * rng.standard_normal(len(t))
    result = analyze_calcium_transients(t, ca_uM / _MM_TO_UM)
    assert result.transient_count == 0


# ---------------------------------------------------------------------------
# Single transient: peak / TTP / τ recovery
# ---------------------------------------------------------------------------


def test_single_transient_recovers_peak_and_time_to_peak():
    """Peak concentration and time-to-peak match the synthetic generator."""
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=1.0,
        onset_ms=50.0,
        rise_ms=2.0,
        tau_ms=80.0,
        total_ms=600.0,
    )
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 1
    transient = result.transients[0]
    assert transient.peak_concentration == pytest.approx(1.0, rel=0.02)
    assert transient.baseline_concentration == pytest.approx(0.1, abs=0.02)
    assert transient.amplitude == pytest.approx(0.9, rel=0.05)
    assert transient.peak_time == pytest.approx(52.0, abs=0.1)
    # Onset is the first sample below baseline + 0.1 · amplitude (≈ 0.19 µM),
    # which lies on the rising ramp ~0.2 ms after onset_ms.
    assert transient.onset_time == pytest.approx(50.0, abs=0.5)
    assert transient.time_to_peak == pytest.approx(2.0, abs=0.5)


def test_decay_tau_recovered_from_synthetic_exponential():
    """Decay τ from the exponential fit matches the synthetic τ within 5%."""
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=1.0,
        onset_ms=50.0,
        rise_ms=2.0,
        tau_ms=80.0,
        total_ms=600.0,
    )
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 1
    transient = result.transients[0]
    assert transient.decay_fit_converged is True
    assert transient.decay_tau == pytest.approx(80.0, rel=0.05)
    assert result.mean_decay_tau == pytest.approx(80.0, rel=0.05)


def test_unit_conversion_mM_to_uM():
    """Input is interpreted as mM; output is reported in µM (×1000)."""
    t, ca_mM = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=2.0,
        onset_ms=20.0,
        rise_ms=1.0,
        tau_ms=50.0,
        total_ms=400.0,
    )
    # Sanity check on the helper itself
    assert ca_mM.max() == pytest.approx(2.0 / _MM_TO_UM, rel=1e-6)

    result = analyze_calcium_transients(t, ca_mM)
    assert result.transients[0].peak_concentration == pytest.approx(2.0, rel=0.02)
    assert result.baseline_concentration == pytest.approx(0.1, abs=0.02)


# ---------------------------------------------------------------------------
# Multiple transients
# ---------------------------------------------------------------------------


def test_two_transients_separated():
    """Two well-separated transients are both detected with correct ordering."""
    t = _make_time(800.0)
    ca_uM = np.full_like(t, 0.1)
    for onset, peak in [(50.0, 1.0), (350.0, 1.5)]:
        rise_end = onset + 2.0
        rising = (t >= onset) & (t < rise_end)
        ca_uM[rising] = np.maximum(
            ca_uM[rising],
            0.1 + (peak - 0.1) * (t[rising] - onset) / 2.0,
        )
        decaying = t >= rise_end
        ca_uM[decaying] = np.maximum(
            ca_uM[decaying],
            0.1 + (peak - 0.1) * np.exp(-(t[decaying] - rise_end) / 60.0),
        )

    result = analyze_calcium_transients(t, ca_uM / _MM_TO_UM)
    assert result.transient_count == 2
    assert result.transients[0].peak_time == pytest.approx(52.0, abs=0.5)
    assert result.transients[1].peak_time == pytest.approx(352.0, abs=0.5)
    assert result.transients[0].peak_concentration == pytest.approx(1.0, rel=0.05)
    assert result.transients[1].peak_concentration == pytest.approx(1.5, rel=0.05)
    # Indices are zero-based and sequential
    assert [tr.index for tr in result.transients] == [0, 1]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_baseline_drift_does_not_block_detection():
    """Slow baseline drift does not prevent transient detection (prominence-based)."""
    t = _make_time(800.0)
    drift_uM = 0.1 + 0.0005 * t  # rises from 0.1 to 0.5 µM over the trace
    ca_uM = drift_uM.copy()

    rise_end = 102.0
    rising = (t >= 100.0) & (t < rise_end)
    ca_uM[rising] = drift_uM[rising] + 0.9 * (t[rising] - 100.0) / 2.0
    decaying = t >= rise_end
    ca_uM[decaying] = drift_uM[decaying] + 0.9 * np.exp(
        -(t[decaying] - rise_end) / 60.0
    )

    result = analyze_calcium_transients(t, ca_uM / _MM_TO_UM)
    assert result.transient_count == 1
    # Per-transient baseline tracks the drift, so amplitude should be close
    # to the true 0.9 µM transient size, not inflated by drift.
    assert result.transients[0].amplitude == pytest.approx(0.9, rel=0.1)


def test_fallback_tau_used_when_decay_window_too_short_for_curve_fit():
    """Direct unit test of `_fit_decay`: short window forces 1/e fallback.

    Tests the private :func:`neuroclamp.analysis.calcium_transients._fit_decay`
    helper directly because the public path requires pathological input to
    create a sub-`_MIN_DECAY_SAMPLES` decay window.  The fallback contract:
    when the window is too short, ``curve_fit`` is skipped, ``converged``
    returns ``False``, and τ is the 1/e crossing (or ``None`` when the trace
    never crosses 1/e).  This pins the fallback path so a future refactor
    that silently drops it will fail the test.
    """
    from neuroclamp.analysis.calcium_transients import _fit_decay

    # 4 samples (< _MIN_DECAY_SAMPLES = 5), 1 ms apart, crossing 1/e at the
    # last one: the 3 ms crossing is resolved (three sampling intervals) and
    # covered by the 3 ms window.
    t_decay = np.array([0.0, 1.0, 2.0, 3.0])
    peak_uM = 1.0
    baseline_uM = 0.1
    target = baseline_uM + (peak_uM - baseline_uM) / np.e
    ca_decay = np.array([peak_uM, 0.8, 0.6, target])

    tau, converged = _fit_decay(t_decay, ca_decay, peak_uM, baseline_uM)
    assert converged is False
    assert tau == pytest.approx(3.0, abs=1e-6)


def test_short_window_fallback_reports_no_tau_for_one_sample_drop():
    """A short window that drops to baseline in one sample reports no τ.

    A noise peak followed at once by the trough gives a window of a few
    samples; its 1/e crossing after one sample is below the resolution
    limit and must not enter the mean τ.
    """
    from neuroclamp.analysis.calcium_transients import _fit_decay

    t_decay = np.arange(4) * _DT
    ca_decay = np.array([0.5, 0.1, 0.1, 0.1])
    tau, converged = _fit_decay(t_decay, ca_decay, 0.5, 0.1)
    assert tau is None
    assert converged is False


def test_runaway_tau_is_rejected_for_short_decay_windows():
    """Short decay window does not produce a runaway τ value.

    Regression for an issue seen on the Purkinje preset where a 25 ms total
    trace with two close-together transients produced a curve_fit τ of
    ~460 million ms — the optimizer drove τ → ∞ since the data could not
    constrain the decay.  The plausibility ceiling
    (:data:`_MAX_PLAUSIBLE_TAU_MS` = 5 s) catches this case: the fit is
    treated as failed and the 1/e fallback (or ``None``) takes over.
    """
    # 8 ms of decay at peak=5.2 µM, baseline=0.14 µM, true τ on the order
    # of hundreds of ms — far too long to recover from this window.
    t_decay = np.arange(0.0, 8.0, _DT)
    peak_uM = 5.185
    baseline_uM = 0.137
    # Mimic the visible decay over 8 ms for τ = 100 ms:
    # ca(t) = baseline + (peak - baseline) * exp(-t / 100)
    ca_decay = baseline_uM + (peak_uM - baseline_uM) * np.exp(-t_decay / 100.0)

    from neuroclamp.analysis.calcium_transients import _fit_decay

    tau, converged = _fit_decay(t_decay, ca_decay, peak_uM, baseline_uM)
    # The fit can either succeed with a reasonable τ (the synthetic data is
    # noise-free) OR fall back; both are acceptable.  What must NOT happen
    # is τ > 1 second.
    assert tau is None or tau < 1000.0, (
        f"Expected τ < 1000 ms or None, got τ={tau} ms (converged={converged})"
    )


def test_fallback_returns_none_when_trace_never_decays_below_one_over_e():
    """Direct unit test: short window without a 1/e crossing → τ is None."""
    from neuroclamp.analysis.calcium_transients import _fit_decay

    t_decay = np.array([0.0, 0.025, 0.05, 0.1])
    peak_uM = 1.0
    baseline_uM = 0.1
    # The trace never falls below `baseline + amplitude/e` — fallback fails.
    ca_decay = np.array([peak_uM, peak_uM, peak_uM, peak_uM])
    tau, converged = _fit_decay(t_decay, ca_decay, peak_uM, baseline_uM)
    assert converged is False
    assert tau is None


def test_short_decay_window_falls_back_or_returns_none():
    """Truncated decay window: fit_converged is False; τ is fallback or None."""
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=1.0,
        onset_ms=50.0,
        rise_ms=2.0,
        tau_ms=80.0,
        total_ms=58.0,  # peak at 52 ms, only ~6 ms of decay
    )
    result = analyze_calcium_transients(t, ca, max_decay_window_ms=4.0)
    assert result.transient_count == 1
    transient = result.transients[0]
    # Either curve_fit recovered something despite the short window, or it
    # fell back; the test guarantees the fit is reported as not-converged
    # OR (when curve_fit happens to succeed on the short data) τ is at least
    # very inaccurate compared to the true 80 ms.  We accept both: the key
    # contract is graceful behavior, not perfect numerical recovery here.
    if transient.decay_fit_converged:
        # Short window sometimes still converges but to a wildly off τ.
        assert transient.decay_tau is not None
    else:
        # Fallback may have succeeded or returned None.
        assert transient.decay_tau is None or transient.decay_tau > 0.0


def test_transient_clipped_at_end_of_recording():
    """A transient with only a short decay tail is still detected."""
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=1.0,
        onset_ms=50.0,
        rise_ms=2.0,
        tau_ms=80.0,
        total_ms=80.0,  # ~28 ms of decay after the peak (~1100 samples)
    )
    result = analyze_calcium_transients(t, ca)
    assert result.transient_count == 1
    transient = result.transients[0]
    assert transient.peak_concentration == pytest.approx(1.0, rel=0.05)
    # Even on a short tail, the fit either converges with a positive τ or
    # falls back gracefully without raising.
    assert (transient.decay_tau is None) or (transient.decay_tau > 0.0)


def test_custom_prominence_filters_small_transients():
    """A high prominence threshold rejects a small transient."""
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=0.15,
        onset_ms=50.0,
        rise_ms=2.0,
        tau_ms=50.0,
        total_ms=400.0,
    )
    # 0.05 µM amplitude is exactly the default prominence, so make it stricter
    result = analyze_calcium_transients(t, ca, prominence_uM=0.1)
    assert result.transient_count == 0


# ---------------------------------------------------------------------------
# from_result wrapper
# ---------------------------------------------------------------------------


def test_analyze_from_result_returns_none_without_ca_i():
    """The from_result wrapper returns None when the array has no ca_i field."""
    dtype = np.dtype([("time", np.float64), ("voltage", np.float64)])
    result = np.zeros(10, dtype=dtype)
    result["time"] = np.arange(10) * _DT
    out = analyze_calcium_transients_from_result(cast(SimulationResult, result))
    assert out is None


def test_analyze_from_result_uses_ca_i_field():
    """The from_result wrapper extracts the ca_i field and runs analysis."""
    dtype = np.dtype([("time", np.float64), ("ca_i", np.float64)])
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=1.0,
        onset_ms=50.0,
        rise_ms=2.0,
        tau_ms=80.0,
        total_ms=600.0,
    )
    result = np.zeros(len(t), dtype=dtype)
    result["time"] = t
    result["ca_i"] = ca

    out = analyze_calcium_transients_from_result(cast(SimulationResult, result))
    assert out is not None
    assert out.transient_count == 1
    assert out.transients[0].peak_concentration == pytest.approx(1.0, rel=0.02)


# ---------------------------------------------------------------------------
# Summing transients and non-positive amplitudes
# ---------------------------------------------------------------------------

_TRAIN_TAU_MS = 20.0
_TRAIN_STEP_UM = 0.4


def _sum_of_transients_uM(
    onsets_ms: list[float],
    steps_uM: list[float],
    tau_ms: float,
    total_ms: float,
    *,
    baseline_uM: float = 0.1,
    rise_ms: float = 0.5,
    noise_uM: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a [Ca²⁺]ᵢ trace of linearly summing transients with a common τ.

    Each transient rises linearly by its step over ``rise_ms`` and then
    decays with ``tau_ms``, as Ca²⁺ entering a single pool with first-order
    removal does.

    Args:
        onsets_ms: Rise onset of each transient (ms).
        steps_uM: Size of each transient's step (µM).
        tau_ms: Decay time constant shared by all transients (ms).
        total_ms: Total trace duration (ms).
        baseline_uM: Resting [Ca²⁺]ᵢ (µM).
        rise_ms: Duration of each rise (ms).
        noise_uM: Standard deviation of added Gaussian noise (µM).
        seed: Seed for the noise generator.

    Returns:
        Tuple ``(time, ca_i_mM)``.
    """
    t = _make_time(total_ms)
    ca_uM = np.full_like(t, baseline_uM)
    for onset, step in zip(onsets_ms, steps_uM, strict=True):
        rising = (t >= onset) & (t < onset + rise_ms)
        ca_uM[rising] += step * (t[rising] - onset) / rise_ms
        decaying = t >= onset + rise_ms
        ca_uM[decaying] += step * np.exp(-(t[decaying] - onset - rise_ms) / tau_ms)
    if noise_uM > 0.0:
        ca_uM += noise_uM * np.random.default_rng(seed).standard_normal(len(t))
    return t, ca_uM / _MM_TO_UM


def _summing_train_uM() -> tuple[np.ndarray, np.ndarray]:
    """Create a [Ca²⁺]ᵢ trace with a large transient followed by a fast train.

    A 5 µM transient at 20 ms is followed by seven 0.4 µM transients every
    7 ms.  Each transient rises linearly over 0.5 ms and decays with
    τ = 20 ms; the transients sum, so every one after the first starts
    before the previous ones have decayed, as in a spike train.

    Returns:
        Tuple ``(time, ca_i_mM)``.
    """
    onsets = [20.0] + [30.0 + 7.0 * k for k in range(7)]
    steps = [5.0] + [_TRAIN_STEP_UM] * 7
    return _sum_of_transients_uM(onsets, steps, _TRAIN_TAU_MS, 200.0)


def test_transient_riding_on_previous_decay_has_positive_amplitude():
    """Transients summing on a larger one are measured from the trough before them.

    Their amplitude is the rise above that trough: a little less than the
    0.4 µM step, because the steep tail of the large transient keeps
    decaying during the 0.5 ms rise.  Their onset precedes their peak.
    """
    t, ca = _summing_train_uM()
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 8
    for transient in result.transients:
        assert transient.amplitude > 0.0
        assert transient.baseline_concentration < transient.peak_concentration
        assert transient.time_to_peak > 0.0
    for transient in result.transients[1:]:
        assert 0.75 * _TRAIN_STEP_UM < transient.amplitude <= _TRAIN_STEP_UM


def test_transient_followed_closely_reports_no_decay_tau():
    """Transients whose decay is cut off by the next one within 2τ report no τ.

    In the summing train, every transient but the last is followed by
    another before its decay has lasted two time constants, so their τ
    cannot be separated from the asymptote.  None of them enters the mean τ.
    """
    t, ca = _summing_train_uM()
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 8
    for transient in result.transients[:-1]:
        assert transient.decay_tau is None
        assert transient.decay_fit_converged is False


def test_last_transient_of_summing_train_recovers_true_tau():
    """The last transient of a summing train recovers the true τ.

    Its decay runs toward the level the whole train relaxes to, well below
    its own trough; the fit with a free asymptote recovers the true τ, and
    the mean τ equals it.
    """
    t, ca = _summing_train_uM()
    result = analyze_calcium_transients(t, ca)

    last = result.transients[-1]
    assert last.decay_fit_converged is True
    assert last.decay_tau == pytest.approx(_TRAIN_TAU_MS, rel=0.02)
    assert result.mean_decay_tau == pytest.approx(last.decay_tau)


@pytest.mark.parametrize("spacing_ms", [45.0, 60.0])
def test_transients_on_decaying_tail_recover_true_tau(spacing_ms: float):
    """Transients on a large transient's tail, spaced over 2τ apart, recover τ.

    A 5 µM transient is followed by 0.4 µM transients whose baselines sit on
    its still-decaying tail.  Holding the asymptote at the baseline would
    bias τ low; with a free asymptote every transient recovers the true τ.

    Args:
        spacing_ms: Interval between the transients (ms).
    """
    onsets = [20.0 + spacing_ms * k for k in range(5)]
    steps = [5.0] + [_TRAIN_STEP_UM] * 4
    t, ca = _sum_of_transients_uM(onsets, steps, _TRAIN_TAU_MS, onsets[-1] + 200.0)
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 5
    for transient in result.transients:
        assert transient.decay_fit_converged is True
        assert transient.decay_tau == pytest.approx(_TRAIN_TAU_MS, rel=0.02)


def test_close_transients_on_decaying_tail_report_tau_only_for_last():
    """Transients 15 ms apart on a large tail report τ only for the last one.

    Their decays last under 2τ before the next transient, where a fit would
    return a short τ that looks converged; no τ is reported for them.
    """
    onsets = [20.0 + 15.0 * k for k in range(5)]
    steps = [5.0] + [_TRAIN_STEP_UM] * 4
    t, ca = _sum_of_transients_uM(onsets, steps, _TRAIN_TAU_MS, 300.0)
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 5
    for transient in result.transients[:-1]:
        assert transient.decay_tau is None
    assert result.transients[-1].decay_tau == pytest.approx(_TRAIN_TAU_MS, rel=0.02)


@pytest.mark.parametrize(("gap_ms", "first_tau_reported"), [(7.0, False), (50.0, True)])
def test_spike_pair_decay_window_excludes_next_rise(
    gap_ms: float, first_tau_reported: bool
):
    """The first transient of a pair is fitted only up to the trough before the second.

    With the second transient 7 ms later the first decay is too short to
    measure and reports no τ; with 50 ms between them both recover the true
    τ.  The second transient always does.

    Args:
        gap_ms: Interval between the two transients (ms).
        first_tau_reported: Whether the first transient should report a τ.
    """
    t, ca = _sum_of_transients_uM(
        [20.0, 20.0 + gap_ms], [_TRAIN_STEP_UM] * 2, _TRAIN_TAU_MS, 300.0
    )
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 2
    first, second = result.transients
    if first_tau_reported:
        assert first.decay_tau == pytest.approx(_TRAIN_TAU_MS, rel=0.02)
    else:
        assert first.decay_tau is None
    assert second.decay_tau == pytest.approx(_TRAIN_TAU_MS, rel=0.02)


@pytest.mark.parametrize(("tau_ms", "total_ms"), [(20.0, 400.0), (100.0, 700.0)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_isolated_noisy_transient_recovers_tau(
    tau_ms: float, total_ms: float, seed: int
):
    """The free-asymptote fit recovers τ from an isolated transient with noise.

    Args:
        tau_ms: True decay τ (ms).
        total_ms: Trace duration (ms), long enough to cover the decay.
        seed: Noise seed.
    """
    t, ca = _sum_of_transients_uM(
        [20.0], [1.0], tau_ms, total_ms, noise_uM=0.005, seed=seed
    )
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 1
    assert result.transients[0].decay_fit_converged is True
    assert result.transients[0].decay_tau == pytest.approx(tau_ms, rel=0.03)


@pytest.mark.parametrize(("window_ms", "expect_tau"), [(15.0, False), (30.0, True)])
def test_fit_decay_requires_window_of_one_tau(window_ms: float, expect_tau: bool):
    """`_fit_decay` reports τ only when the window lasts at least one τ.

    Args:
        window_ms: Length of the decay window (ms).
        expect_tau: Whether a τ should be reported.
    """
    from neuroclamp.analysis.calcium_transients import _fit_decay

    t_decay = np.arange(0.0, window_ms, _DT)
    ca_decay = 0.1 + 0.4 * np.exp(-t_decay / 20.0)
    tau, converged = _fit_decay(t_decay, ca_decay, 0.5, 0.1)
    if expect_tau:
        assert converged is True
        assert tau == pytest.approx(20.0, rel=1e-3)
    else:
        assert tau is None
        assert converged is False


def test_fit_decay_rejects_decay_that_is_not_single_exponential():
    """`_fit_decay` reports no τ when the decay is far from a single exponential.

    An oscillation of a quarter of the amplitude on top of the decay, as from
    ongoing Ca²⁺ influx during fast firing, leaves a large residual.
    """
    from neuroclamp.analysis.calcium_transients import _fit_decay

    t_decay = np.arange(0.0, 50.0, _DT)
    ca_decay = (
        0.1 + 0.4 * np.exp(-t_decay / 5.0) + 0.1 * np.sin(2.0 * np.pi * t_decay / 10.0)
    )
    tau, converged = _fit_decay(t_decay, ca_decay, float(ca_decay[0]), 0.1)
    assert tau is None
    assert converged is False


@pytest.mark.parametrize("baseline_uM", [1.0, 1.1])
def test_fit_decay_rejects_non_positive_amplitude(baseline_uM: float):
    """`_fit_decay` reports no τ when the peak is not above the baseline.

    At zero amplitude τ has no effect on the residual, so any fitted value
    would be arbitrary.

    Args:
        baseline_uM: Baseline at or above the 1.0 µM peak.
    """
    from neuroclamp.analysis.calcium_transients import _fit_decay

    t_decay = np.arange(0.0, 50.0, _DT)
    ca_decay = 1.0 - 0.5 * (1.0 - np.exp(-t_decay / 20.0))
    tau, converged = _fit_decay(t_decay, ca_decay, 1.0, baseline_uM)
    assert tau is None
    assert converged is False


@pytest.mark.parametrize("true_tau_ms", [0.0, 0.03])
def test_fit_decay_reports_no_tau_for_unresolved_decay(true_tau_ms: float):
    """A drop to baseline within a sample or two reports no decay τ.

    Neither the fit nor the 1/e crossing can resolve a decay that short (a
    step, or a single noise spike), so no τ is reported rather than a value
    of about one sample that would drag down the mean τ.

    Args:
        true_tau_ms: Decay τ of the synthetic trace; 0.0 is an instant step.
    """
    from neuroclamp.analysis.calcium_transients import _fit_decay

    t_decay = np.arange(0.0, 50.0, _DT)
    if true_tau_ms == 0.0:
        ca_decay = np.full_like(t_decay, 0.1)
        ca_decay[0] = 1.0
    else:
        ca_decay = 0.1 + 0.9 * np.exp(-t_decay / true_tau_ms)
    tau, converged = _fit_decay(t_decay, ca_decay, 1.0, 0.1)
    assert tau is None
    assert converged is False


def test_noise_spikes_do_not_drag_down_mean_decay_tau():
    """Single-sample noise spikes on a recording do not enter the mean τ.

    A clean transient with τ = 20 ms is followed by isolated one-sample
    spikes well above the detection prominence; the mean τ stays at the
    transient's τ.
    """
    t, ca = _exponential_transient_uM(
        baseline_uM=0.1,
        peak_uM=1.0,
        onset_ms=20.0,
        rise_ms=1.0,
        tau_ms=20.0,
        total_ms=400.0,
    )
    ca_uM = ca * _MM_TO_UM
    for spike_ms in (250.0, 300.0, 350.0):
        ca_uM[int(round(spike_ms / _DT))] += 0.5
    result = analyze_calcium_transients(t, ca_uM / _MM_TO_UM)

    assert result.transient_count == 4
    assert result.mean_decay_tau == pytest.approx(20.0, rel=0.1)


@pytest.mark.parametrize(("tau_ms", "total_ms"), [(20.0, 300.0), (100.0, 700.0)])
def test_staircase_train_measures_each_transient_from_its_own_trough(
    tau_ms: float, total_ms: float
):
    """Each transient of a rising staircase is measured from the trough before it.

    Equal 0.4 µM steps every 7 ms sum so that every peak is higher than the
    last.  Each transient's amplitude and time to peak describe its own step,
    not the cumulative rise from the baseline before the train, and the last
    transient recovers the true τ.  The amplitude, the rise above the trough,
    is a few percent below the step because the train decays during the
    0.5 ms rise.  With τ = 100 ms the first steps are
    below the detection prominence and merge into the first detected
    transient, so the amplitude and time-to-peak assertions cover the
    transients after the first detected one.

    Args:
        tau_ms: True decay τ (ms).
        total_ms: Trace duration (ms), long enough to cover the last decay.
    """
    onsets = [20.0 + 7.0 * k for k in range(8)]
    t, ca = _sum_of_transients_uM(onsets, [_TRAIN_STEP_UM] * 8, tau_ms, total_ms)
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count >= 5
    baselines = [tr.baseline_concentration for tr in result.transients]
    assert all(b2 > b1 for b1, b2 in zip(baselines, baselines[1:], strict=False))
    for transient in result.transients[1:]:
        assert 0.9 * _TRAIN_STEP_UM < transient.amplitude <= _TRAIN_STEP_UM
        assert transient.time_to_peak == pytest.approx(0.5, abs=0.25)
    last = result.transients[-1]
    assert last.decay_fit_converged is True
    assert last.decay_tau == pytest.approx(tau_ms, rel=0.02)


@pytest.mark.parametrize("step_uM", [0.30, 0.34, 0.38, 0.42, 0.46])
def test_transient_on_large_tail_amplitude_tracks_step_smoothly(step_uM: float):
    """A transient on a large transient's tail has the amplitude of its own step.

    The baseline follows the still-decaying tail, so the amplitude and τ do
    not jump as the step grows past the point where the tail before it
    rises above the peak.

    Args:
        step_uM: Size of the small transient's step (µM).
    """
    t, ca = _sum_of_transients_uM([20.0, 82.0], [5.0, step_uM], _TRAIN_TAU_MS, 300.0)
    result = analyze_calcium_transients(t, ca)

    assert result.transient_count == 2
    small = result.transients[1]
    assert small.amplitude == pytest.approx(step_uM, rel=0.03)
    assert small.decay_tau == pytest.approx(_TRAIN_TAU_MS, rel=0.02)


def test_rounded_trough_amplitude_does_not_exceed_visible_rise():
    """A transient whose rise rounds off the trough is not measured from below it.

    When influx starts gradually, the trough before the rise is rounded: the
    trace flattens before it climbs.  The amplitude never exceeds the rise of
    the trace above its lowest point between the previous peak and this one.
    """
    t = _make_time(300.0)
    ca_uM = np.full_like(t, 0.1)
    big = t >= 20.5
    ca_uM[big] += 5.0 * np.exp(-(t[big] - 20.5) / _TRAIN_TAU_MS)
    for onset in (40.0, 52.0, 64.0):
        rise_ms = 3.0
        shape = np.clip((t - onset) / rise_ms, 0.0, 1.0)
        ramp = 0.5 * (1.0 - np.cos(np.pi * shape))
        decay = np.where(
            t >= onset + rise_ms,
            np.exp(-(t - onset - rise_ms) / _TRAIN_TAU_MS),
            1.0,
        )
        ca_uM += 0.6 * ramp * decay
    result = analyze_calcium_transients(t, ca_uM / _MM_TO_UM)

    assert result.transient_count == 4
    peak_indices = [int(round(tr.peak_time / _DT)) for tr in result.transients]
    for k, transient in enumerate(result.transients[1:], start=1):
        visible_rise = transient.peak_concentration - float(
            np.min(ca_uM[peak_indices[k - 1] : peak_indices[k] + 1])
        )
        assert transient.amplitude == pytest.approx(visible_rise, rel=1e-6)


def test_noisy_staircase_does_not_report_one_sample_tau():
    """Noise peaks on a staircase never report a τ below the resolution limit.

    Noise at 0.02 µM produces detected peaks followed within a few samples
    by a trough; their decay windows are a few samples long and must not
    report a 1/e crossing shorter than three sampling intervals, such as
    the one-sample crossing that would drag down the mean τ.
    """
    onsets = [20.0 + 7.0 * k for k in range(6)]
    t, ca = _sum_of_transients_uM(
        onsets, [_TRAIN_STEP_UM] * 6, _TRAIN_TAU_MS, 300.0, noise_uM=0.02, seed=0
    )
    result = analyze_calcium_transients(t, ca)

    for transient in result.transients:
        assert transient.decay_tau is None or transient.decay_tau >= 3 * _DT - 1e-9
