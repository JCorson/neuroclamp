"""Unit tests for the neuroclamp.analysis.burst_metrics module.

Verifies burst detection, threshold estimation, per-burst and aggregate
metric computation, and edge-case behavior using synthetic
:class:`APAnalysisResult` instances.  Tests that drive a real simulation
live in tests/integration/test_burst_metrics_simulation.py.
"""

from typing import cast

import numpy as np
import pytest

from neuroclamp.analysis.ap_metrics import APAnalysisResult, SpikeMetrics
from neuroclamp.analysis.burst_metrics import (
    _BURST_QUIESCENCE_RATIO,
    _EDGE_QUIESCENCE_MIN_MS,
    BurstAnalysisResult,
    analyze_bursts,
    analyze_bursts_from_result,
)
from neuroclamp.clamp_simulations import SimulationResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Mirrors neuroclamp.analysis.burst_metrics._TIGHT_CLUSTER_MAX_ISI_MS — the
# threshold the default-fixed path returns and applies to grouping when no
# auto-histogram bimodality is detected.
_DEFAULT_THRESHOLD_MS = 12.0


def _make_ap_result(peak_times: list[float]) -> APAnalysisResult:
    """Build a synthetic :class:`APAnalysisResult` from a list of peak times.

    The :class:`SpikeMetrics` records carry only the fields needed by the
    burst analyzer (``peak_time``).  Other fields are populated with
    plausible placeholder values so the dataclass remains valid.

    Args:
        peak_times: Spike peak times (ms) in chronological order.

    Returns:
        A populated :class:`APAnalysisResult` whose ``isis`` are computed
        from consecutive ``peak_times``.
    """
    spikes = [
        SpikeMetrics(
            index=i,
            threshold_voltage=-50.0,
            threshold_time=t - 0.5,
            peak_voltage=30.0,
            peak_time=float(t),
            rise_time=0.5,
            half_width=1.0,
            ahp_depth=-70.0,
        )
        for i, t in enumerate(peak_times)
    ]
    isis = [peak_times[i + 1] - peak_times[i] for i in range(len(peak_times) - 1)]
    return APAnalysisResult(
        spike_count=len(spikes),
        spikes=spikes,
        isis=isis,
        mean_threshold_voltage=-50.0 if spikes else None,
        mean_peak_voltage=30.0 if spikes else None,
        mean_rise_time=0.5 if spikes else None,
        mean_half_width=1.0 if spikes else None,
        mean_ahp_depth=-70.0 if spikes else None,
        mean_isi=float(np.mean(isis)) if isis else None,
        firing_rate=(1000.0 / float(np.mean(isis))) if isis else None,
    )


def _triangular_voltage(time: np.ndarray, peak_times: list[float]) -> np.ndarray:
    """Build a synthetic voltage trace with triangular spikes at ``peak_times``.

    Each spike is a 2 ms-wide triangular peak rising from -70 mV to +30 mV
    so :func:`analyze_aps` will detect it via dV/dt.

    Args:
        time: Time array in ms (uniformly sampled).
        peak_times: Locations of spike peaks (ms).

    Returns:
        Voltage array in mV with the same shape as ``time``.
    """
    voltage = np.full_like(time, -70.0)
    half_width_ms = 0.5
    for pt in peak_times:
        mask = np.abs(time - pt) <= half_width_ms
        if not np.any(mask):
            continue
        # Linear ramp peak.
        local = 1.0 - np.abs(time[mask] - pt) / half_width_ms
        voltage[mask] = -70.0 + 100.0 * local
    return voltage


# ---------------------------------------------------------------------------
# Edge cases: empty / single-spike / single-burst
# ---------------------------------------------------------------------------


def test_no_spikes_returns_empty_result() -> None:
    """Zero spikes should yield zero bursts and the default fixed threshold."""
    ap = _make_ap_result([])
    result = analyze_bursts(ap, recording_window_ms=(0.0, 1000.0))
    assert result.burst_count == 0
    assert result.bursts == []
    assert result.unburst_spike_count == 0
    assert result.mean_spikes_per_burst is None
    assert result.mean_intra_burst_frequency is None
    assert result.mean_inter_burst_interval is None
    assert result.duty_cycle is None
    assert result.isi_threshold == pytest.approx(_DEFAULT_THRESHOLD_MS)
    assert result.threshold_method == "default-fixed"


def test_single_spike_returns_zero_bursts_and_one_unburst_spike() -> None:
    """A single spike with default min_spikes_per_burst=2 is unburst, not a burst."""
    ap = _make_ap_result([100.0])
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    assert result.burst_count == 0
    assert result.unburst_spike_count == 1
    assert result.threshold_method == "default-fixed"


def test_single_spike_with_min_one_returns_one_burst() -> None:
    """A single spike with min_spikes_per_burst=1 forms a single-spike burst."""
    ap = _make_ap_result([100.0])
    # A single spike has no ISI, so the default-fixed path would also keep
    # it as a one-spike burst; pinning the threshold selects the "user" path.
    result = analyze_bursts(
        ap,
        recording_window_ms=(0.0, 500.0),
        isi_threshold_ms=50.0,
        min_spikes_per_burst=1,
    )
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 1
    assert result.bursts[0].duration == pytest.approx(0.0)
    assert result.bursts[0].intra_burst_frequency is None
    assert result.unburst_spike_count == 0


def test_single_burst_no_inter_burst_interval() -> None:
    """A clean cluster with all ISIs below threshold yields one burst with no IBI."""
    peak_times = [10.0, 15.0, 20.0, 25.0, 30.0]  # 5 spikes, 5 ms ISIs
    ap = _make_ap_result(peak_times)
    # Pin a user threshold to exercise the explicit grouping path this
    # test cares about.  Without a pin this input would still group into
    # one burst on the default-fixed path (covered by
    # ``test_uniform_short_isis_group_as_one_burst_via_default_fixed``);
    # pinning here keeps the test focused on threshold-based grouping
    # rather than the tight-cluster semantics.
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0), isi_threshold_ms=50.0)
    assert result.burst_count == 1
    burst = result.bursts[0]
    assert burst.spike_count == 5
    assert burst.start_time == pytest.approx(10.0)
    assert burst.end_time == pytest.approx(30.0)
    assert burst.duration == pytest.approx(20.0)
    assert burst.intra_burst_frequency == pytest.approx(200.0)
    assert burst.mean_intra_burst_isi == pytest.approx(5.0)
    assert result.mean_inter_burst_interval is None
    assert result.duty_cycle == pytest.approx(20.0 / 500.0)


# ---------------------------------------------------------------------------
# Burst counting and frequency recovery
# ---------------------------------------------------------------------------


def test_two_bursts_with_clean_gap() -> None:
    """Two well-separated clusters should produce two bursts with the expected IBI."""
    # Burst A: spikes at 10, 15, 20, 25 (3 ISIs of 5 ms).
    # Burst B: spikes at 200, 205, 210, 215 (3 ISIs of 5 ms).
    # Gap between burst A end (25) and burst B start (200) = 175 ms.
    peak_times = [10.0, 15.0, 20.0, 25.0, 200.0, 205.0, 210.0, 215.0]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(
        ap, recording_window_ms=(0.0, 1000.0), isi_threshold_ms=50.0
    )
    assert result.burst_count == 2
    assert result.threshold_method == "user"
    assert result.mean_spikes_per_burst == pytest.approx(4.0)
    assert result.mean_intra_burst_frequency == pytest.approx(200.0)
    assert result.mean_inter_burst_interval == pytest.approx(175.0)
    assert result.duty_cycle == pytest.approx((15.0 + 15.0) / 1000.0)


def test_intra_burst_frequency_recovery() -> None:
    """A 5-spike burst with 10 ms ISIs should report ≈ 100 Hz."""
    peak_times = [10.0, 20.0, 30.0, 40.0, 50.0]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(
        ap, recording_window_ms=(0.0, 1000.0), isi_threshold_ms=50.0
    )
    assert result.burst_count == 1
    assert result.bursts[0].intra_burst_frequency == pytest.approx(100.0)


def test_duty_cycle_computation() -> None:
    """Duty cycle should equal sum-of-burst-durations / total duration."""
    peak_times = [100.0, 110.0, 120.0, 130.0, 200.0, 210.0, 220.0, 230.0]
    ap = _make_ap_result(peak_times)
    # Burst A duration = 30, Burst B duration = 30, total in burst = 60 ms
    # IBI gap = 200 - 130 = 70 ms (above 50 ms threshold) → two bursts.
    result = analyze_bursts(
        ap, recording_window_ms=(0.0, 1000.0), isi_threshold_ms=50.0
    )
    assert result.burst_count == 2
    assert result.duty_cycle == pytest.approx(60.0 / 1000.0)


# ---------------------------------------------------------------------------
# Threshold method selection
# ---------------------------------------------------------------------------


def test_identical_isis_fall_back_to_default_threshold() -> None:
    """Identical ISIs fall back to the default and group as one tight cluster."""
    # All ISIs identical at 5 ms → log10 spread is 0; the np.ptp early
    # exit must engage and the analyzer must fall back to 12 ms.  Every
    # ISI is below the tight-cluster maximum and there are ≤7 of them,
    # so they group into a single burst set apart by quiet on both sides.
    peak_times = list(np.cumsum([100.0, *([5.0] * 6)]))
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 200.0))
    assert result.threshold_method == "default-fixed"
    assert result.isi_threshold == pytest.approx(_DEFAULT_THRESHOLD_MS)
    assert result.burst_count == 1


def test_exactly_min_isis_for_histogram_attempts_auto() -> None:
    """At the boundary of the histogram threshold, auto-detect should be tried."""
    # 4 ISIs is the minimum supported; with a clear bimodal split the
    # histogram path should still fire.
    peak_times = list(np.cumsum([10.0, 5.0, 5.0, 200.0, 5.0]))
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    # Boundary triggers histogram; clear bimodality may or may not be
    # detected at this small sample size, but the method must not be "user".
    assert result.threshold_method in {"auto-histogram", "default-fixed"}


def test_default_threshold_used_when_few_isis() -> None:
    """Fewer than 4 ISIs fall back to the fixed default and group as one cluster."""
    # 2 ISIs of 10 ms each — too few for the histogram, but a clean tight
    # cluster, so they group into a single burst with the 12 ms default
    # threshold.
    peak_times = [100.0, 110.0, 120.0]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 200.0))
    assert result.isi_threshold == pytest.approx(_DEFAULT_THRESHOLD_MS)
    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 1


def test_auto_histogram_threshold_detects_bimodal_distribution() -> None:
    """A clearly bimodal ISI distribution should trigger auto-histogram detection."""
    # Build five 5 ms ISIs (intra-burst) and four 200 ms ISIs (inter-burst).
    # Spike peak times constructed by cumulative-summing the chosen ISIs.
    isi_pattern = [5.0, 5.0, 5.0, 5.0, 5.0, 200.0, 200.0, 200.0, 200.0]
    peak_times = list(np.cumsum([10.0, *isi_pattern]))
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 2000.0))
    assert result.threshold_method == "auto-histogram"
    assert 5.0 < result.isi_threshold < 200.0


def test_unimodal_isis_fall_back_to_default() -> None:
    """A unimodal tonic-rate ISI distribution has no bursts.

    A tonic train with ISIs around 50 ms must not be regrouped as a single
    tight cluster.  Every ISI is well above the 12 ms tight-cluster maximum,
    so no cluster forms and every spike is unburst.
    """
    rng = np.random.default_rng(seed=0)
    isis = list(50.0 + rng.normal(0.0, 1.0, size=12))  # tightly clustered around 50
    peak_times = list(np.cumsum([10.0, *isis]))
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 2000.0))
    assert result.threshold_method == "default-fixed"
    assert result.isi_threshold == pytest.approx(_DEFAULT_THRESHOLD_MS)
    assert result.burst_count == 0
    assert result.unburst_spike_count == ap.spike_count


def test_uniform_short_isis_group_as_one_burst_via_default_fixed() -> None:
    """A short uniform tight cluster groups into one burst on the default-fixed path.

    A ``default-fixed`` outcome alone is not enough to declare "no burst
    here" — it conflates tonic firing (ISIs spread across the tonic range)
    with a real LTS-style tight cluster (every ISI well below the
    tight-cluster ISI maximum).  For a short cluster (≤7 ISIs) where every
    ISI is below the tight-cluster threshold, the analyzer falls through
    to grouping with the 12 ms default and produces one burst.  Tonic
    protection is exercised by ``test_unimodal_isis_fall_back_to_default``
    and the integration tests.
    """
    peak_times = [100.0, 105.0, 110.0, 115.0, 120.0]  # uniform 5 ms ISIs → unimodal
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    assert result.threshold_method == "default-fixed"
    assert result.isi_threshold == pytest.approx(_DEFAULT_THRESHOLD_MS)
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 5
    assert result.unburst_spike_count == 0


def test_few_spike_tight_lts_burst_no_user_threshold() -> None:
    """An LTS-style cluster (4 spikes, 3 ms ISIs) groups into one burst without a pin.

    A TC LTS rebound burst has 3–7
    spikes at 200–500 Hz, giving 2–6 ISIs of 3–5 ms.  The histogram path
    cannot run (too few ISIs and unimodal), so auto-detect falls to
    ``default-fixed``; the default-fixed path must still group the
    spikes into one burst, otherwise the UI silently drops the rebound
    burst.
    """
    peak_times = [100.0, 103.0, 106.0, 109.0]  # 3 ISIs of 3 ms (≈333 Hz)
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 4
    assert result.bursts[0].intra_burst_frequency == pytest.approx(1000.0 / 3.0)
    assert result.unburst_spike_count == 0


def test_three_spike_tight_burst_no_user_threshold() -> None:
    """A 3-spike tight cluster (2 short ISIs) groups as one burst without a pin."""
    peak_times = [100.0, 105.0, 110.0]  # 2 ISIs of 5 ms
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 3
    assert result.unburst_spike_count == 0


def test_oversized_slow_cluster_rejected_even_when_isolated() -> None:
    """A long cluster slower than the LTS band is not a burst, even if isolated.

    Nine spikes at 8 ms ISIs (125 Hz) are set apart by long silence on both
    sides, but a cluster of more than eight spikes must also have a mean ISI
    of at most 6 ms.
    """
    peak_times = [float(100.0 + 8.0 * i) for i in range(9)]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 0
    assert result.unburst_spike_count == 9


def test_just_above_tight_cluster_max_isi_does_not_fall_through() -> None:
    """A unimodal cluster with ISIs just above the tight-cluster max stays unburst.

    Regression guard against the textbook tonic-firing band: HH at
    +10 µA/cm² and Purkinje at depolarizing step both fire at ~50–60 Hz
    in the literature (ISIs 17–20 ms; Raman & Bean 1999), well above the
    12 ms tight-cluster maximum.  A short snippet of textbook-rate tonic
    firing must therefore have no burst even when it happens to fit under
    the count cap.
    """
    peak_times = [float(10.0 + 17.0 * i) for i in range(6)]  # 5 ISIs of 17 ms (~59 Hz)
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))
    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 0
    assert result.unburst_spike_count == 6


def test_user_supplied_threshold_overrides_auto() -> None:
    """An explicit ``isi_threshold_ms`` should bypass auto-detection."""
    peak_times = [10.0, 15.0, 20.0, 100.0, 105.0, 110.0, 200.0]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0), isi_threshold_ms=30.0)
    assert result.threshold_method == "user"
    assert result.isi_threshold == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# min_spikes_per_burst filter and unburst counting
# ---------------------------------------------------------------------------


def test_min_spikes_per_burst_filter() -> None:
    """A short cluster shorter than ``min_spikes_per_burst`` should be unburst."""
    # Cluster A: spikes at 10, 15 (1 ISI of 5 ms) → only 2 spikes.
    # Long gap.
    # Cluster B: spikes at 200, 205, 210, 215 (3 ISIs of 5 ms) → 4 spikes.
    peak_times = [10.0, 15.0, 200.0, 205.0, 210.0, 215.0]
    ap = _make_ap_result(peak_times)
    # With min_spikes_per_burst=3, only the second cluster qualifies.
    result = analyze_bursts(
        ap,
        recording_window_ms=(0.0, 500.0),
        isi_threshold_ms=50.0,
        min_spikes_per_burst=3,
    )
    assert result.burst_count == 1
    assert result.unburst_spike_count == 2
    assert result.bursts[0].spike_count == 4


def test_all_isis_above_threshold_yields_zero_bursts() -> None:
    """When every ISI exceeds the threshold no group reaches min_spikes_per_burst."""
    peak_times = [10.0, 200.0, 400.0, 600.0, 800.0]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(
        ap, recording_window_ms=(0.0, 1000.0), isi_threshold_ms=50.0
    )
    assert result.burst_count == 0
    # 5 isolated single-spike "groups", each rejected by min_spikes_per_burst=2.
    assert result.unburst_spike_count == 5
    assert result.duty_cycle is None


# ---------------------------------------------------------------------------
# from_result wrapper
# ---------------------------------------------------------------------------


def test_analyze_bursts_from_result_consumes_simulation_result() -> None:
    """``analyze_bursts_from_result`` should match an explicit two-step pipeline."""
    dt = 0.025
    duration_ms = 1000.0
    time = np.arange(0.0, duration_ms, dt)
    peak_times = [100.0, 105.0, 110.0, 115.0, 500.0, 505.0, 510.0, 515.0]
    voltage = _triangular_voltage(time, peak_times)

    dtype = np.dtype([("time", np.float64), ("voltage", np.float64)])
    arr = np.empty(len(time), dtype=dtype)
    arr["time"] = time
    arr["voltage"] = voltage
    result = cast(SimulationResult, arr)

    burst_result = analyze_bursts_from_result(result, isi_threshold_ms=50.0)

    assert isinstance(burst_result, BurstAnalysisResult)
    assert burst_result.burst_count == 2
    assert burst_result.threshold_method == "user"
    assert burst_result.mean_inter_burst_interval == pytest.approx(385.0, rel=0.05)


# ---------------------------------------------------------------------------
# Oversized (more than 8 spike) clusters
# ---------------------------------------------------------------------------


def test_terminating_oversized_tight_cluster_retained_as_lts_burst() -> None:
    """An oversized tight cluster followed by a long gap is retained as an LTS burst.

    16 spikes at uniform 3 ms ISIs (mean ISI within the LTS band at ~333 Hz)
    start 100 ms into the recording and are followed by an isolated spike
    ~400 ms later.  The quiet on both sides far exceeds the quiescence ratio,
    so the analyzer retains the cluster as a single burst on the default-fixed
    path.  The trailing isolated spike becomes unburst because it is a single
    spike.
    """
    cluster_isis = [3.0] * 15  # 16 spikes, 15 ISIs of 3 ms
    cluster_times = list(np.cumsum([100.0, *cluster_isis]))  # t=100..145 ms
    isolated_spike = [cluster_times[-1] + 400.0]  # t≈545 ms
    peak_times = cluster_times + isolated_spike

    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 600.0))

    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 16
    # The trailing isolated spike is unburst (does not meet min_spikes_per_burst=2).
    assert result.unburst_spike_count == 1


def test_oversized_tight_cluster_to_trace_end_rejected_as_tonic() -> None:
    """An oversized tight cluster running to the recording end is not a burst.

    16 spikes at uniform 3 ms ISIs are the last spikes in the recording, which
    ends only 3 ms after the final spike.  That tail is far below
    ``_EDGE_QUIESCENCE_MIN_MS``, so the spikes are counted as unburst.
    """
    cluster_isis = [3.0] * 15  # 16 spikes, 15 ISIs of 3 ms
    cluster_times = list(np.cumsum([100.0, *cluster_isis]))
    trace_end = cluster_times[-1] + 3.0

    ap = _make_ap_result(cluster_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, trace_end))

    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 0
    assert result.unburst_spike_count == 16


def test_oversized_tight_cluster_with_quiescent_tail_retained() -> None:
    """An oversized cluster ending ~145 ms with a long quiescent tail is retained.

    16 spikes at 3 ms ISIs end near t=145 ms and the recording ends at 400 ms
    with no further spikes.  The ~255 ms tail exceeds both the quiescence
    ratio and ``_EDGE_QUIESCENCE_MIN_MS``.
    """
    cluster_isis = [3.0] * 15  # 16 spikes, 15 ISIs of 3 ms
    cluster_times = list(np.cumsum([100.0, *cluster_isis]))

    ap = _make_ap_result(cluster_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 400.0))

    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 16


def test_oversized_tight_cluster_short_tail_rejected() -> None:
    """An oversized cluster with a tail just below the edge minimum is rejected.

    Same 16-spike 3 ms cluster as above, but the recording ends
    ``_EDGE_QUIESCENCE_MIN_MS - 1`` ms (29 ms) after the last spike.
    """
    cluster_isis = [3.0] * 15  # 16 spikes, 15 ISIs of 3 ms
    cluster_times = list(np.cumsum([100.0, *cluster_isis]))
    trace_end = cluster_times[-1] + (_EDGE_QUIESCENCE_MIN_MS - 1.0)

    ap = _make_ap_result(cluster_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, trace_end))

    assert result.burst_count == 0
    assert result.unburst_spike_count == 16


def test_oversized_cluster_mid_trace_needs_only_the_ratio_before_it() -> None:
    """The 30 ms edge minimum applies only at recording edges, not mid-trace.

    Ten spikes at 3 ms ISIs follow a lone spike after a 20 ms gap: the gap is
    above 3.5 times the 3 ms mean ISI but below ``_EDGE_QUIESCENCE_MIN_MS``.
    The cluster is accepted because the gap is a real inter-spike interval,
    not a recording edge.
    """
    assert _BURST_QUIESCENCE_RATIO * 3.0 < 20.0 < _EDGE_QUIESCENCE_MIN_MS
    cluster_times = list(np.cumsum([120.0, *([3.0] * 9)]))  # 10 spikes
    peak_times = [100.0, *cluster_times, cluster_times[-1] + 300.0]

    result = analyze_bursts(
        _make_ap_result(peak_times), recording_window_ms=(0.0, 1000.0)
    )

    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 10
    assert result.unburst_spike_count == 2


def test_oversized_tight_cluster_short_interburst_gap_rejected_as_tonic() -> None:
    """Clusters separated by a gap below the quiescence ratio are not bursts.

    16 spikes at uniform 4 ms ISIs (mean ISI = 4 ms) are followed, after a
    13 ms gap, by four more spikes at 4 ms ISIs.  The gap closes the group
    (13 > 12 ms) but is below the required 3.5 × 4 = 14 ms, so neither the
    oversized cluster nor the short one that follows counts as a burst.
    """
    cluster_isis = [4.0] * 15  # 16 spikes
    cluster_times = list(np.cumsum([100.0, *cluster_isis]))
    gap_ms = 13.0
    assert gap_ms > _DEFAULT_THRESHOLD_MS, "gap must close the burst group"
    assert gap_ms < _BURST_QUIESCENCE_RATIO * 4.0, "gap must be below the ratio"
    tail_times = [cluster_times[-1] + gap_ms + i * 4.0 for i in range(4)]

    ap = _make_ap_result(cluster_times + tail_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 500.0))

    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 0
    assert result.unburst_spike_count == 20


# ---------------------------------------------------------------------------
# Quiescence rule on the default-fixed path
# ---------------------------------------------------------------------------


def test_purkinje_first_sweep_spike_pair_is_not_a_burst() -> None:
    """A spontaneous spike pair 6.6 ms into the recording is not a burst.

    The pair is close to the recording start, so there is no quiet before it
    that is long compared with its 8 ms ISI.
    """
    ap = _make_ap_result([6.6, 14.6, 30.4, 57.3])
    result = analyze_bursts(ap, recording_window_ms=(0.0, 70.0))
    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 0
    assert result.unburst_spike_count == 4


def test_purkinje_second_sweep_start_train_is_not_a_burst() -> None:
    """A tonic train that starts 6.6 ms into the recording is not a burst."""
    isis = [6.4, 6.3, 7.0, 7.4, 7.7, 7.8, 7.9]
    peak_times = list(np.cumsum([6.6, *isis]))
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, 70.0))
    assert result.burst_count == 0
    assert result.unburst_spike_count == 8


def test_quiet_after_just_below_ratio_rejected_and_at_ratio_accepted() -> None:
    """The quiet after a cluster must reach the ratio times its mean ISI."""
    mean_isi = 4.0
    required = _BURST_QUIESCENCE_RATIO * mean_isi
    for gap, expected_bursts in ((required - 0.1, 0), (required, 1)):
        peak_times = [100.0, 104.0, 108.0, 108.0 + gap]
        result = analyze_bursts(
            _make_ap_result(peak_times), recording_window_ms=(0.0, 1000.0)
        )
        assert result.burst_count == expected_bursts
        assert result.unburst_spike_count == 4 - 3 * expected_bursts


def test_quiet_before_just_below_ratio_rejected_and_at_ratio_accepted() -> None:
    """The quiet before a cluster must reach the ratio times its mean ISI."""
    mean_isi = 4.0
    required = _BURST_QUIESCENCE_RATIO * mean_isi
    for gap, expected_bursts in ((required - 0.1, 0), (required, 1)):
        start = 100.0 + gap
        peak_times = [100.0, start, start + 4.0, start + 8.0]
        result = analyze_bursts(
            _make_ap_result(peak_times), recording_window_ms=(0.0, 1000.0)
        )
        assert result.burst_count == expected_bursts
        assert result.unburst_spike_count == 4 - 3 * expected_bursts


def test_short_cluster_near_recording_start_needs_only_the_ratio() -> None:
    """A short cluster 18.9 ms in is a burst; one 6.6 ms in is not."""
    onset = list(np.cumsum([18.9, 5.3, 5.3]))
    accepted = analyze_bursts(_make_ap_result(onset), recording_window_ms=(0.0, 300.0))
    assert accepted.burst_count == 1
    assert accepted.bursts[0].spike_count == 3

    early = list(np.cumsum([6.6, 5.3, 5.3]))
    rejected = analyze_bursts(_make_ap_result(early), recording_window_ms=(0.0, 300.0))
    assert rejected.burst_count == 0
    assert rejected.unburst_spike_count == 3


def test_tail_at_recording_end_needs_the_edge_minimum() -> None:
    """A tail above the ratio but below the edge minimum is rejected."""
    peak_times = [100.0, 104.0, 108.0]
    tail_ratio = _BURST_QUIESCENCE_RATIO * 4.0
    assert tail_ratio < 20.0 < _EDGE_QUIESCENCE_MIN_MS

    short = analyze_bursts(
        _make_ap_result(peak_times), recording_window_ms=(0.0, 108.0 + 20.0)
    )
    assert short.burst_count == 0

    long = analyze_bursts(
        _make_ap_result(peak_times),
        recording_window_ms=(0.0, 108.0 + _EDGE_QUIESCENCE_MIN_MS),
    )
    assert long.burst_count == 1


def test_oversized_cluster_at_recording_start_needs_edge_minimum_before() -> None:
    """A 38-spike train needs 30 ms of silence before it at the recording start."""
    isis = [2.0] * 37
    early = list(np.cumsum([6.6, *isis]))
    rejected = analyze_bursts(_make_ap_result(early), recording_window_ms=(0.0, 400.0))
    assert rejected.burst_count == 0
    assert rejected.unburst_spike_count == 38

    late = list(np.cumsum([100.0, *isis]))
    accepted = analyze_bursts(_make_ap_result(late), recording_window_ms=(0.0, 400.0))
    assert accepted.burst_count == 1
    assert accepted.bursts[0].spike_count == 38


@pytest.mark.parametrize("spike_count", [2, 3, 5, 8, 9, 15, 30])
def test_regular_pacemaker_train_has_no_bursts(spike_count: int) -> None:
    """A regular train that fills the recording is tonic at any spike count."""
    isi = 5.0
    peak_times = [isi * (k + 1) for k in range(spike_count)]
    ap = _make_ap_result(peak_times)
    result = analyze_bursts(ap, recording_window_ms=(0.0, isi * (spike_count + 1)))
    assert result.burst_count == 0
    assert result.unburst_spike_count == spike_count


def test_min_spikes_per_burst_one_keeps_isolated_single_spikes() -> None:
    """Single-spike groups have no ISI to compare and are kept as bursts."""
    ap = _make_ap_result([100.0, 300.0])
    result = analyze_bursts(
        ap, recording_window_ms=(0.0, 500.0), min_spikes_per_burst=1
    )
    assert result.threshold_method == "default-fixed"
    assert result.burst_count == 2
    assert [b.spike_count for b in result.bursts] == [1, 1]
    assert result.unburst_spike_count == 0


def test_recording_window_end_before_start_raises() -> None:
    """A recording window whose end precedes its start is rejected."""
    ap = _make_ap_result([100.0, 105.0])
    with pytest.raises(ValueError, match="recording_window_ms"):
        analyze_bursts(ap, recording_window_ms=(10.0, 5.0))


def test_duty_cycle_divides_by_recording_window_length() -> None:
    """The duty cycle denominator is the window length, not its end time."""
    ap = _make_ap_result([100.0, 110.0, 120.0])
    result = analyze_bursts(
        ap, recording_window_ms=(50.0, 550.0), isi_threshold_ms=50.0
    )
    assert result.duty_cycle == pytest.approx(20.0 / 500.0)


# ---------------------------------------------------------------------------
# Stimulus window rule on the default-fixed path
# ---------------------------------------------------------------------------


def test_train_ending_just_before_stimulus_end_is_not_a_burst() -> None:
    """A cluster that stops when the stimulus ends is stimulus-driven."""
    mean_isi = 4.0
    peak_times = [100.0, 104.0, 108.0, 112.0]
    stimulus_end = 112.0 + 29.0
    assert _BURST_QUIESCENCE_RATIO * mean_isi < 29.0 < _EDGE_QUIESCENCE_MIN_MS

    result = analyze_bursts(
        _make_ap_result(peak_times),
        recording_window_ms=(0.0, 1000.0),
        stimulus_window_ms=(50.0, stimulus_end),
    )
    assert result.burst_count == 0
    assert result.unburst_spike_count == 4


def test_cluster_ending_well_before_stimulus_end_is_a_burst() -> None:
    """A cluster that ends max(ratio * mean ISI, 30 ms) before the end is kept."""
    mean_isi = 4.0
    peak_times = [100.0, 104.0, 108.0, 112.0]
    required = max(_BURST_QUIESCENCE_RATIO * mean_isi, _EDGE_QUIESCENCE_MIN_MS)
    for margin, expected_bursts in ((required - 0.1, 0), (required, 1)):
        result = analyze_bursts(
            _make_ap_result(peak_times),
            recording_window_ms=(0.0, 1000.0),
            stimulus_window_ms=(50.0, 112.0 + margin),
        )
        assert result.burst_count == expected_bursts


def test_stimulus_end_edge_scales_with_a_slow_cluster() -> None:
    """For a slow cluster the ratio, not the 30 ms minimum, sets the margin."""
    mean_isi = 10.0
    peak_times = [100.0, 110.0, 120.0]
    required = _BURST_QUIESCENCE_RATIO * mean_isi
    assert required > _EDGE_QUIESCENCE_MIN_MS
    for margin, expected_bursts in ((required - 0.1, 0), (required, 1)):
        result = analyze_bursts(
            _make_ap_result(peak_times),
            recording_window_ms=(0.0, 1000.0),
            stimulus_window_ms=(50.0, 120.0 + margin),
        )
        assert result.burst_count == expected_bursts


def test_cluster_after_the_stimulus_is_unaffected() -> None:
    """A rebound cluster that starts after the stimulus ends is a burst."""
    peak_times = [360.0, 364.0, 368.0]
    result = analyze_bursts(
        _make_ap_result(peak_times),
        recording_window_ms=(0.0, 1000.0),
        stimulus_window_ms=(50.0, 350.0),
    )
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 3


def test_missing_stimulus_window_applies_no_stimulus_rule() -> None:
    """Without a stimulus window the train in the stimulus-end test is a burst."""
    peak_times = [100.0, 104.0, 108.0, 112.0]
    result = analyze_bursts(
        _make_ap_result(peak_times), recording_window_ms=(0.0, 1000.0)
    )
    assert result.burst_count == 1


def test_onset_cluster_shortly_after_stimulus_start_is_a_burst() -> None:
    """Stimulus onset is not an edge: an onset burst 5 ms in is kept."""
    peak_times = [105.0, 109.0, 113.0]
    result = analyze_bursts(
        _make_ap_result(peak_times),
        recording_window_ms=(0.0, 1000.0),
        stimulus_window_ms=(100.0, 600.0),
    )
    assert result.burst_count == 1
    assert result.bursts[0].spike_count == 3


def test_stimulus_window_does_not_affect_a_user_threshold() -> None:
    """A caller-supplied threshold skips the stimulus rule."""
    peak_times = [100.0, 104.0, 108.0, 112.0]
    result = analyze_bursts(
        _make_ap_result(peak_times),
        recording_window_ms=(0.0, 1000.0),
        stimulus_window_ms=(50.0, 113.0),
        isi_threshold_ms=12.0,
    )
    assert result.burst_count == 1


@pytest.mark.parametrize("name", ["recording_window_ms", "stimulus_window_ms"])
@pytest.mark.parametrize(
    "window",
    [(10.0, 5.0), (0.0, float("nan")), (0.0, float("inf")), (float("nan"), 5.0)],
)
def test_invalid_window_raises(name: str, window: tuple[float, float]) -> None:
    """A window that is reversed or has a non-finite end is rejected."""
    ap = _make_ap_result([100.0, 105.0])
    good = (0.0, 500.0)
    recording = window if name == "recording_window_ms" else good
    stimulus = window if name == "stimulus_window_ms" else good
    with pytest.raises(ValueError, match=name):
        analyze_bursts(ap, recording_window_ms=recording, stimulus_window_ms=stimulus)
