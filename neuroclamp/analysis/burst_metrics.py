"""Burst detection and burst-metric extraction.

Provides :func:`analyze_bursts` for grouping detected action potentials into
bursts and computing standard burst metrics (burst count, spikes per burst,
intra-burst frequency, inter-burst interval, duty cycle), and
:func:`analyze_bursts_from_result` as a convenience wrapper for
:class:`~neuroclamp.clamp_simulations.SimulationResult` structured arrays.

Burst detection consumes the spike list produced by
:func:`~neuroclamp.analysis.ap_metrics.analyze_aps`.  Spikes are grouped
into bursts whose intra-burst inter-spike intervals are at or below a
threshold; bursts are separated by gaps where the inter-spike interval
strictly exceeds the threshold.
The threshold can be supplied by the caller, or auto-detected from a
log-spaced histogram of the inter-spike intervals.  When too few intervals
exist or the distribution is unimodal, the default-fixed path falls back
to the tight-cluster intra-burst cap (~12 ms): contiguous runs of ISIs at
or below this group into bursts; longer ISIs end them.  A primary size cap
on the default-fixed path (≤8 spikes per burst) prevents sustained
high-frequency tonic firing from being fabricated as one giant burst
(issue #290).  Oversized tight clusters that match the LTS rebound
phenotype — fast mean intra-burst ISI (≤ 6 ms, i.e. ≥ 167 Hz) followed by
pronounced post-burst quiescence — are exempted from the size cap and
retained as bursts via a terminating-cluster carve-out.  This correctly
classifies the ~15-spike TRN rebound burst (Huguenard & Prince 1992,
J. Neurosci. 12:3804) while keeping the issue #290 protection intact for
tonic Purkinje and HH presets whose post-train quiescence is short.

For non-bursting neurons (sub-threshold protocols, tonic firing) the
analysis degrades gracefully: ``burst_count`` is 0 and aggregate metrics
are ``None``.

Data classes:
    BurstMetrics: Per-burst measurement record.
    BurstAnalysisResult: Aggregated burst analysis.
"""

# Needed so that the SimulationResult annotation in the *_from_result wrapper
# is not evaluated eagerly at import time — SimulationResult is only imported
# under TYPE_CHECKING to avoid a circular dependency.
from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import numpy as np

from neuroclamp.analysis._units import HZ, MS, UNITLESS
from neuroclamp.analysis.ap_metrics import (
    APAnalysisResult,
    analyze_aps_from_result,
)

if TYPE_CHECKING:
    from neuroclamp.clamp_simulations import SimulationResult

logger = logging.getLogger(__name__)

#: Minimum number of ISIs required to attempt a histogram-based threshold.
_MIN_ISIS_FOR_HISTOGRAM: int = 4

#: Number of bins used in the log-spaced ISI histogram.
_HISTOGRAM_BINS: int = 20

#: Minimum bin separation between the two modes of a putative bimodal ISI
#: distribution.  A smaller separation is treated as unimodal.
_MIN_PEAK_SEPARATION_BINS: int = 2

#: Default minimum number of spikes required to call a group of consecutive
#: spikes a "burst".  Single spikes between long gaps are reported via
#: :attr:`BurstAnalysisResult.unburst_spike_count`.
_DEFAULT_MIN_SPIKES_PER_BURST: int = 2

#: Lower bound on the auto-detected threshold (ms).  Guards against degenerate
#: histogram cases where the minimum lands below the smallest observed ISI.
_AUTO_THRESHOLD_FLOOR_MS: float = 1e-3

#: Minimum bin count for a histogram bin to qualify as a mode.  Prevents
#: single-observation noise from being treated as a peak in narrow
#: unimodal distributions.
_MIN_PEAK_COUNT: int = 2

#: A valid bimodal distribution must have a valley with bin count below
#: this fraction of the smaller of its two peaks.  Rejects shallow dips
#: that are typical of noisy unimodal data.
_VALLEY_DEPTH_FRACTION: float = 0.5

#: Minimum ratio (in log10 ISI space) between the centers of the two
#: candidate peaks.  Genuine burst/pause distributions are typically
#: separated by an order of magnitude or more (e.g. 5 ms intra-burst vs
#: 200 ms inter-burst); narrow noisy unimodal data sees its peak centers
#: only fractions of a log unit apart.  log10(3.0) ≈ 0.48 corresponds to
#: a 3× ratio in linear ISI space, which comfortably accepts real bursts
#: while rejecting noise.
_MIN_PEAK_LOG_RATIO: float = 0.48

#: Maximum ISI (ms) for a default-fixed cluster to be treated as a single
#: tight burst rather than a non-burst tonic train.  12 ms ≈ 83 Hz sits
#: below the textbook tonic-firing range (Purkinje ~50 Hz, HH at 10 µA/cm²
#: ~60 Hz, ISIs 17–20 ms; Raman & Bean 1999) and well above burst-mode
#: ISIs (TC LTS 200–500 Hz / 2–5 ms; STN rebound >100 Hz / <10 ms;
#: McCormick & Huguenard 1992 J. Neurophysiol. 68:1384; Beurrier et al.
#: 1999 J. Neurosci. 19:599).  In this simulator the protected tonic
#: presets actually fire faster than the textbook rates (HH and Purkinje
#: both ~210 Hz at 10 µA/cm²), so the count cap below provides the
#: primary protection against fast sustained trains; the ISI cap guards
#: against slower textbook-rate tonic firing that future presets or
#: parameter sweeps may produce.
_TIGHT_CLUSTER_MAX_ISI_MS: float = 12.0

#: Maximum ISI count for the tight-cluster carve-out.  Real LTS-style
#: bursts top out at 7–8 spikes (TC LTS 3–7 spikes; STN rebound 3–8
#: spikes), i.e. ≤7 ISIs; any longer cluster is a sustained
#: high-frequency tonic train, not a single burst.
_TIGHT_CLUSTER_MAX_ISIS: int = 7

#: Minimum ratio of the post-cluster gap to the cluster's mean intra-burst
#: ISI for an oversized tight cluster to be retained as a terminating LTS
#: rebound rather than reclassified as a segment of a sustained tonic train.
#: A 5× gap-to-ISI ratio (~2 ms mean ISI / 10 ms gap) comfortably
#: distinguishes LTS post-burst quiescence (Huguenard & Prince 1992 TRN:
#: AHP-driven pause of 100–400 ms) from tonic inter-spike gaps (typically
#: < 2× the mean ISI at steady state).
_LTS_TERMINATION_GAP_RATIO: float = 5.0

#: Maximum mean intra-burst ISI (ms) for an oversized cluster to qualify as
#: an LTS rebound.  6 ms (~167 Hz) sits squarely in the LTS burst range
#: (TRN: 200–600 Hz; Huguenard & Prince 1992, J. Neurosci. 12:3804) while
#: excluding the slower tonic-firing bands (HH and Purkinje ~210 Hz in this
#: simulator, ISIs ~4.8 ms, but tonic trains are rejected by the count cap
#: or the terminating-gap check; textbook tonic rates 50–100 Hz are excluded
#: by this ISI cap).
_LTS_MAX_INTRA_BURST_ISI_MS: float = 6.0

#: Minimum quiescent window (ms) after the final spike of an oversized
#: cluster for the cluster to count as a terminated LTS rebound when no
#: subsequent spike exists to provide a trailing gap.  30 ms is above the
#: HH short-stimulus tonic train's measured post-last-spike tail (~11 ms at
#: 170 ms total duration) and well below the TRN post-burst quiescence
#: (~119 ms at 900 ms total duration), so this threshold cleanly separates
#: the two cases without weakening the issue #290 tonic regression test.
_LTS_QUIESCENT_TAIL_MS: float = 30.0


@dataclasses.dataclass(frozen=True)
class BurstMetrics:
    """Metrics for a single detected burst.

    Attributes:
        index: Zero-based burst number within the trace.
        start_time: Peak time of the first spike in the burst (ms).
        end_time: Peak time of the last spike in the burst (ms).
        duration: ``end_time - start_time`` (ms); 0 for single-spike bursts.
        spike_count: Number of spikes contained in the burst.
        intra_burst_frequency: Mean firing rate within the burst (Hz),
            computed as ``(spike_count - 1) * 1000 / duration``.  ``None``
            for single-spike bursts (which have zero duration).
        mean_intra_burst_isi: Mean of the inter-spike intervals inside the
            burst (ms).  ``None`` for single-spike bursts.
    """

    index: int = dataclasses.field(metadata=UNITLESS)
    start_time: float = dataclasses.field(metadata=MS)
    end_time: float = dataclasses.field(metadata=MS)
    duration: float = dataclasses.field(metadata=MS)
    spike_count: int = dataclasses.field(metadata=UNITLESS)
    intra_burst_frequency: float | None = dataclasses.field(metadata=HZ)
    mean_intra_burst_isi: float | None = dataclasses.field(metadata=MS)


@dataclasses.dataclass(frozen=True)
class BurstAnalysisResult:
    """Complete burst analysis of a spike train.

    Attributes:
        burst_count: Number of detected bursts.
        bursts: Per-burst metrics.
        unburst_spike_count: Number of spikes that were not assigned to any
            burst because they were isolated by long inter-spike intervals.
        mean_spikes_per_burst: Mean ``spike_count`` across detected bursts,
            or ``None`` when no bursts were detected.
        mean_intra_burst_frequency: Mean ``intra_burst_frequency`` across
            multi-spike bursts, or ``None`` when no multi-spike burst exists.
        mean_inter_burst_interval: Mean gap between the end of one burst and
            the start of the next (ms), or ``None`` when fewer than two
            bursts were detected.
        duty_cycle: Fraction of the recording window spent inside a burst
            (``sum(burst.duration) / total_duration``).  ``None`` when no
            bursts were detected.
        isi_threshold_ms: The inter-spike interval threshold (ms) used to
            separate intra-burst ISIs from inter-burst gaps.  Always set,
            even when no bursts were detected, so downstream consumers can
            display the threshold that was applied.
        threshold_method: How :attr:`isi_threshold_ms` was determined.  One
            of ``"auto-histogram"``, ``"default-fixed"``, or ``"user"``.
            ``"default-fixed"`` carries the tight-cluster intra-burst cap
            (12 ms): the grouper finds bursts whenever a contiguous run of
            ISIs falls inside that cap.  Clusters with more than
            :data:`_TIGHT_CLUSTER_MAX_ISIS` + 1 spikes are subject to the
            terminating-cluster carve-out (see :func:`analyze_bursts`) —
            retained as bursts only when they match the LTS rebound
            phenotype, otherwise folded into the unburst count to preserve
            tonic-train protection (issue #290).
    """

    burst_count: int = dataclasses.field(metadata=UNITLESS)
    bursts: list[BurstMetrics]
    unburst_spike_count: int = dataclasses.field(metadata=UNITLESS)
    mean_spikes_per_burst: float | None = dataclasses.field(metadata=UNITLESS)
    mean_intra_burst_frequency: float | None = dataclasses.field(metadata=HZ)
    mean_inter_burst_interval: float | None = dataclasses.field(metadata=MS)
    duty_cycle: float | None = dataclasses.field(metadata=UNITLESS)
    isi_threshold_ms: float = dataclasses.field(metadata=MS)
    threshold_method: str


def _estimate_isi_threshold(isis: list[float]) -> tuple[float, str]:
    """Estimate the intra/inter-burst ISI threshold from a list of ISIs.

    The estimator builds a histogram of ``log10(isis)`` and looks for a
    bimodal distribution.  When two non-adjacent peaks separated by a
    strictly lower minimum are present, the threshold is placed at the bin
    minimum (in linear ms).  Otherwise the function falls back to
    :data:`_TIGHT_CLUSTER_MAX_ISI_MS` and reports method
    ``"default-fixed"``: this is the same threshold the grouper applies
    when no histogram-derived threshold is available, so a contiguous run
    of intra-burst-territory ISIs (each ≤ 12 ms) groups into a burst while
    longer ISIs end it.

    Args:
        isis: Inter-spike intervals (ms).  Values must be positive.

    Returns:
        Tuple ``(threshold_ms, method)`` where ``method`` is one of
        ``"auto-histogram"`` or ``"default-fixed"``.
    """
    if len(isis) < _MIN_ISIS_FOR_HISTOGRAM:
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"

    isi_arr = np.asarray(isis, dtype=float)
    if np.any(isi_arr <= 0.0) or not np.all(np.isfinite(isi_arr)):
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"

    log_isi = np.log10(isi_arr)
    if float(np.ptp(log_isi)) < 1e-6:
        # All ISIs are essentially identical → no meaningful split possible.
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"

    hist, edges = np.histogram(log_isi, bins=_HISTOGRAM_BINS)

    # Find local maxima: bins strictly greater than the left neighbor and
    # at least as great as the right, populated above _MIN_PEAK_COUNT.  The
    # asymmetric ``> left`` / ``>= right`` tie-breaker is intentional: on a
    # plateau (e.g. ``[2, 3, 3, 2]``) it registers a single peak at the
    # plateau's left edge instead of two adjacent peaks, which would later
    # be filtered out by ``_MIN_PEAK_SEPARATION_BINS`` anyway.  The
    # _MIN_PEAK_COUNT floor rejects single-observation bumps that arise in
    # narrow unimodal distributions.
    n_bins = len(hist)
    peaks: list[int] = []
    for i in range(n_bins):
        if hist[i] < _MIN_PEAK_COUNT:
            continue
        left = hist[i - 1] if i > 0 else -1
        right = hist[i + 1] if i + 1 < n_bins else -1
        if hist[i] > left and hist[i] >= right:
            peaks.append(i)

    if len(peaks) < 2:
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"

    # Pick the two largest peaks that are both well-separated in bin index
    # and in log10 ISI space.  The latter ensures genuine order-of-magnitude
    # separation between bursts and gaps; narrow unimodal data with a ~1×
    # peak-to-peak ratio is rejected.
    peaks_sorted = sorted(peaks, key=lambda b: hist[b], reverse=True)
    left_peak = right_peak = -1
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    for i in range(len(peaks_sorted)):
        for j in range(i + 1, len(peaks_sorted)):
            a, b = sorted((peaks_sorted[i], peaks_sorted[j]))
            log_gap = float(bin_centers[b] - bin_centers[a])
            if b - a >= _MIN_PEAK_SEPARATION_BINS and log_gap >= _MIN_PEAK_LOG_RATIO:
                left_peak, right_peak = a, b
                break
        if left_peak != -1:
            break

    if left_peak == -1:
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"

    # Locate the minimum-count bin between the two peaks.  Require the
    # valley to be substantially lower than the smaller peak — shallow dips
    # are a hallmark of noisy unimodal data, not true bimodality.
    between = hist[left_peak + 1 : right_peak]
    if len(between) == 0:
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"
    min_offset = int(np.argmin(between))
    min_bin = left_peak + 1 + min_offset
    smaller_peak_count = min(hist[left_peak], hist[right_peak])
    if hist[min_bin] >= smaller_peak_count * _VALLEY_DEPTH_FRACTION:
        return _TIGHT_CLUSTER_MAX_ISI_MS, "default-fixed"

    # Threshold = midpoint of the chosen bin in log space, converted back to ms.
    log_threshold = 0.5 * (edges[min_bin] + edges[min_bin + 1])
    threshold_ms = float(10.0**log_threshold)
    threshold_ms = max(
        _AUTO_THRESHOLD_FLOOR_MS, min(threshold_ms, float(isi_arr.max()))
    )
    return threshold_ms, "auto-histogram"


def _group_spikes_into_bursts(
    peak_times: list[float],
    isis: list[float],
    threshold_ms: float,
    min_spikes_per_burst: int,
) -> tuple[list[BurstMetrics], list[float | None], int]:
    """Walk the spike list and partition spikes into bursts.

    A burst extends through every spike whose preceding ISI is at or below
    ``threshold_ms``.  An ISI strictly above the threshold ends the current
    burst; the next spike starts a new candidate burst.  Candidate bursts
    with fewer than ``min_spikes_per_burst`` spikes are discarded; their
    spikes are added to the unburst count.

    Args:
        peak_times: Spike peak times (ms), in order.
        isis: Inter-spike intervals (ms).  ``len(isis)`` must equal
            ``len(peak_times) - 1``.
        threshold_ms: Maximum intra-burst ISI (ms).
        min_spikes_per_burst: Minimum spikes for a group to count as a burst.

    Returns:
        Tuple ``(bursts, trailing_gaps, unburst_spike_count)``.  ``bursts``
        is the list of per-burst metrics in chronological order;
        ``trailing_gaps`` is a parallel list giving the ISI (ms) immediately
        following each burst's last spike (the gap that closed the group),
        or ``None`` when the group was closed by reaching the end of the
        spike list; ``unburst_spike_count`` is the number of spikes that
        were dropped from short candidate groups.
    """
    bursts: list[BurstMetrics] = []
    trailing_gaps: list[float | None] = []
    unburst = 0

    n_spikes = len(peak_times)
    if n_spikes == 0:
        return bursts, trailing_gaps, 0

    # Walk through ISIs, breaking groups whenever an ISI exceeds threshold.
    # Groups are closed both when an inter-burst gap is found and at the
    # end of the spike list.  A 0-ISI single-spike trace falls through to
    # the "close the final group" line and is handled there.
    group_start = 0  # index into peak_times of the first spike in the group
    group_isis: list[float] = []

    def _close_group(end_idx: int, gap_ms: float | None) -> None:
        """Finalize the current candidate group ending at ``end_idx``.

        Promotes the group to a :class:`BurstMetrics` when its spike count
        meets ``min_spikes_per_burst``; otherwise its spikes are added to
        the running unburst count.  When promoted, the trailing gap that
        closed the group is appended to ``trailing_gaps`` in parallel.

        Args:
            end_idx: Index (in ``peak_times``) of the last spike in the group.
            gap_ms: The ISI (ms) that closed this group, or ``None`` when
                the group was closed by the end of the spike list.
        """
        nonlocal unburst
        spike_count = end_idx - group_start + 1
        if spike_count >= min_spikes_per_burst:
            start_t = float(peak_times[group_start])
            end_t = float(peak_times[end_idx])
            duration = end_t - start_t
            if spike_count > 1 and duration > 0:
                freq: float | None = (spike_count - 1) * 1000.0 / duration
                mean_isi: float | None = (
                    float(np.mean(group_isis)) if group_isis else None
                )
            else:
                freq = None
                mean_isi = None
            bursts.append(
                BurstMetrics(
                    index=len(bursts),
                    start_time=start_t,
                    end_time=end_t,
                    duration=duration,
                    spike_count=spike_count,
                    intra_burst_frequency=freq,
                    mean_intra_burst_isi=mean_isi,
                )
            )
            trailing_gaps.append(gap_ms)
        else:
            unburst += spike_count

    for i, isi in enumerate(isis):
        if isi <= threshold_ms:
            group_isis.append(float(isi))
        else:
            _close_group(i, float(isi))
            group_start = i + 1
            group_isis = []

    # Close the final group at the last spike; no following ISI exists.
    _close_group(n_spikes - 1, None)

    return bursts, trailing_gaps, unburst


def _empty_result(
    isi_threshold_ms: float,
    threshold_method: str,
    unburst_spike_count: int = 0,
) -> BurstAnalysisResult:
    """Return a result representing a trace with no detected bursts.

    Args:
        isi_threshold_ms: Threshold that was applied (ms).
        threshold_method: How the threshold was chosen.
        unburst_spike_count: Number of spikes to surface as unburst.
            Defaults to 0; the only caller is the zero-spike path in
            :func:`analyze_bursts`, which always uses the default.

    Returns:
        A :class:`BurstAnalysisResult` with ``burst_count`` of 0 and all
        aggregate metrics set to ``None``.
    """
    return BurstAnalysisResult(
        burst_count=0,
        bursts=[],
        unburst_spike_count=unburst_spike_count,
        mean_spikes_per_burst=None,
        mean_intra_burst_frequency=None,
        mean_inter_burst_interval=None,
        duty_cycle=None,
        isi_threshold_ms=isi_threshold_ms,
        threshold_method=threshold_method,
    )


def _is_terminating_lts_cluster(
    burst: BurstMetrics,
    trailing_gap_ms: float | None,
    trace_end_time_ms: float,
) -> bool:
    """Return True when an oversized tight cluster is a terminating LTS rebound.

    An oversized cluster (more than :data:`_TIGHT_CLUSTER_MAX_ISIS` + 1 spikes)
    is retained as a burst only when it matches the TRN/TC LTS rebound
    phenotype (Huguenard & Prince 1992, J. Neurosci. 12:3804): fast
    intra-burst ISIs consistent with the LTS frequency band, followed by
    pronounced post-burst quiescence driven by the IKCa AHP.  A cluster that
    runs through the last recorded spike with insufficient quiescence is
    treated as a sustained tonic train and folded back into the unburst
    count, preserving the issue #290 protection.

    Args:
        burst: The candidate burst to evaluate.
        trailing_gap_ms: The ISI (ms) immediately following the burst's last
            spike, or ``None`` when the burst closes at the end of the spike
            list.
        trace_end_time_ms: The last time point of the recording (ms).  Used
            as the quiescent-window reference when ``trailing_gap_ms`` is
            ``None``.

    The single-gap assumption is intentional: a leading tonic segment
    interrupted by one pause of at least :data:`_LTS_TERMINATION_GAP_RATIO`
    × mean intra-burst ISI is treated as LTS termination and retained as a
    burst.  This means only the trailing quiescence needs to be long enough;
    the cluster need not be the last activity in the trace.

    Returns:
        ``True`` when the cluster should be retained as a burst; ``False``
        when it should be reclassified as tonic and folded into the unburst
        count.
    """
    mean_isi = burst.mean_intra_burst_isi
    if mean_isi is None or mean_isi > _LTS_MAX_INTRA_BURST_ISI_MS:
        return False
    if trailing_gap_ms is not None:
        return trailing_gap_ms >= _LTS_TERMINATION_GAP_RATIO * mean_isi
    # No following spike: require a long enough quiescent window to the
    # end of the recording.
    return (trace_end_time_ms - burst.end_time) >= _LTS_QUIESCENT_TAIL_MS


def analyze_bursts(
    ap_result: APAnalysisResult,
    *,
    total_duration_ms: float,
    isi_threshold_ms: float | None = None,
    min_spikes_per_burst: int = _DEFAULT_MIN_SPIKES_PER_BURST,
    _trace_end_time_ms: float | None = None,
) -> BurstAnalysisResult:
    """Group detected spikes into bursts and compute burst metrics.

    Args:
        ap_result: AP analysis from :func:`~neuroclamp.analysis.analyze_aps`.
            Provides the spike list and ISIs that drive grouping.
        total_duration_ms: Length of the recording window (ms).  Used as the
            denominator of :attr:`BurstAnalysisResult.duty_cycle`.  Typically
            ``time[-1] - time[0]``.
        isi_threshold_ms: Optional user-supplied threshold (ms).  When
            ``None``, the function attempts a histogram-based auto-detect.
            If auto-detect cannot find a bimodal split it returns method
            ``"default-fixed"`` with threshold
            :data:`_TIGHT_CLUSTER_MAX_ISI_MS` (12 ms): contiguous runs of
            ISIs at or below this group into bursts, longer ISIs end them.
            In the default-fixed path a size cap of
            :data:`_TIGHT_CLUSTER_MAX_ISIS` + 1 spikes per burst applies,
            so sustained high-frequency tonic firing is not fabricated into
            one giant burst (issue #290).  Oversized clusters that match the
            LTS rebound phenotype — fast mean ISI (≤ 6 ms) and pronounced
            post-burst quiescence — are retained via
            :func:`_is_terminating_lts_cluster`, allowing the ~16-spike TRN
            rebound (Huguenard & Prince 1992) to be reported correctly while
            the tonic-train protection for Purkinje and HH presets is
            preserved.  Caller-supplied (``"user"``) and histogram-derived
            (``"auto-histogram"``) thresholds bypass the cap entirely.
        min_spikes_per_burst: Minimum spike count for a group to count as a
            burst.  Defaults to 2; isolated spikes are tracked via
            :attr:`BurstAnalysisResult.unburst_spike_count`.
        _trace_end_time_ms: Last time point of the recording (ms), used as
            the quiescent-window reference for the LTS termination check
            when an oversized cluster ends at the last spike.  When
            ``None``, defaults to the last spike's peak time, which is the
            safe choice for callers that do not know the recording window.

    Returns:
        A :class:`BurstAnalysisResult` with per-burst and aggregate metrics.
    """
    if isi_threshold_ms is not None:
        threshold = float(isi_threshold_ms)
        method = "user"
    else:
        threshold, method = _estimate_isi_threshold(list(ap_result.isis))

    if ap_result.spike_count == 0:
        return _empty_result(threshold, method)

    # 1-spike traces fall through to the grouper so they are correctly
    # routed to ``unburst_spike_count`` under the default
    # ``min_spikes_per_burst=2`` (or to a single 1-spike burst when the
    # caller has lowered the minimum).
    peak_times = [s.peak_time for s in ap_result.spikes]
    trace_end = (
        float(_trace_end_time_ms)
        if _trace_end_time_ms is not None
        else float(peak_times[-1])
    )
    bursts, trailing_gaps, unburst = _group_spikes_into_bursts(
        peak_times,
        list(ap_result.isis),
        threshold,
        min_spikes_per_burst,
    )

    # In the default-fixed path, apply a size cap so sustained
    # high-frequency tonic firing (issue #290) is not fabricated into one
    # giant burst.  Real LTS-style bursts top out at 7–8 spikes (TC LTS
    # 3–7; STN rebound 3–8).  Oversized clusters that match the LTS rebound
    # phenotype (fast mean ISI and pronounced post-burst quiescence, as
    # identified by :func:`_is_terminating_lts_cluster`) are retained so
    # the ~16-spike TRN rebound is reported correctly.  Caller-supplied
    # (``"user"``) and histogram-derived (``"auto-histogram"``) thresholds
    # bypass the cap entirely.
    if method == "default-fixed" and isi_threshold_ms is None and bursts:
        survivors: list[BurstMetrics] = []
        for burst, gap in zip(bursts, trailing_gaps):
            if burst.spike_count <= _TIGHT_CLUSTER_MAX_ISIS + 1:
                survivors.append(burst)
            elif _is_terminating_lts_cluster(burst, gap, trace_end):
                survivors.append(burst)
            else:
                unburst += burst.spike_count
        bursts = [
            BurstMetrics(
                index=i,
                start_time=b.start_time,
                end_time=b.end_time,
                duration=b.duration,
                spike_count=b.spike_count,
                intra_burst_frequency=b.intra_burst_frequency,
                mean_intra_burst_isi=b.mean_intra_burst_isi,
            )
            for i, b in enumerate(survivors)
        ]

    if not bursts:
        return BurstAnalysisResult(
            burst_count=0,
            bursts=[],
            unburst_spike_count=unburst,
            mean_spikes_per_burst=None,
            mean_intra_burst_frequency=None,
            mean_inter_burst_interval=None,
            duty_cycle=None,
            isi_threshold_ms=threshold,
            threshold_method=method,
        )

    spike_counts = [b.spike_count for b in bursts]
    mean_spikes = float(np.mean(spike_counts))

    freq_values = [
        b.intra_burst_frequency for b in bursts if b.intra_burst_frequency is not None
    ]
    mean_freq: float | None = float(np.mean(freq_values)) if freq_values else None

    if len(bursts) >= 2:
        ibis = [
            bursts[k + 1].start_time - bursts[k].end_time
            for k in range(len(bursts) - 1)
        ]
        mean_ibi: float | None = float(np.mean(ibis))
    else:
        mean_ibi = None

    if total_duration_ms > 0:
        duty_cycle: float | None = float(
            sum(b.duration for b in bursts) / total_duration_ms
        )
    else:
        duty_cycle = None

    return BurstAnalysisResult(
        burst_count=len(bursts),
        bursts=bursts,
        unburst_spike_count=unburst,
        mean_spikes_per_burst=mean_spikes,
        mean_intra_burst_frequency=mean_freq,
        mean_inter_burst_interval=mean_ibi,
        duty_cycle=duty_cycle,
        isi_threshold_ms=threshold,
        threshold_method=method,
    )


def analyze_bursts_from_result(
    result: SimulationResult,
    *,
    isi_threshold_ms: float | None = None,
    min_spikes_per_burst: int = _DEFAULT_MIN_SPIKES_PER_BURST,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> BurstAnalysisResult:
    """Extract burst metrics from a :class:`SimulationResult`.

    Convenience wrapper that runs :func:`analyze_aps_from_result` to obtain
    the spike list and then forwards to :func:`analyze_bursts`.  Callers
    that have already run :func:`~neuroclamp.analyze_aps` (or
    :func:`~neuroclamp.analyze_aps_from_result`) on the same trace should
    prefer :func:`analyze_bursts` directly to avoid re-detecting spikes.

    Args:
        result: A structured NumPy array returned by
            :func:`~neuroclamp.simulate_current_clamp` or its voltage-clamp
            equivalents.  Must contain ``"time"`` and ``"voltage"`` fields.
        isi_threshold_ms: Optional user-supplied threshold (ms).
        min_spikes_per_burst: Minimum spike count for a burst.
        dvdt_threshold: dV/dt threshold passed to spike detection (mV/ms).
        min_spike_height: Minimum peak voltage for spike detection (mV).

    Returns:
        A :class:`BurstAnalysisResult`.
    """
    ap_result = analyze_aps_from_result(
        result,
        dvdt_threshold=dvdt_threshold,
        min_spike_height=min_spike_height,
    )
    time = result["time"]
    total_duration_ms = float(time[-1] - time[0]) if len(time) > 1 else 0.0
    return analyze_bursts(
        ap_result,
        total_duration_ms=total_duration_ms,
        isi_threshold_ms=isi_threshold_ms,
        min_spikes_per_burst=min_spikes_per_burst,
        _trace_end_time_ms=float(time[-1]),
    )
