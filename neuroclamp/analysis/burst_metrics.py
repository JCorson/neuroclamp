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
or below this group into candidate clusters; longer ISIs end them.  On
this path a cluster counts as a burst only when quiet sets it apart on
both sides: the silence before its first spike and after its last spike
must each be at least :data:`_BURST_QUIESCENCE_RATIO` times the cluster's
mean ISI, with the recording edges handled separately (see
:func:`analyze_bursts`).  Steady tonic firing therefore has no bursts,
because its gaps are about as long as its ISIs.  The end of the stimulus
window is an edge too: a cluster that ends inside it must end well before the
stimulus does, since a train that stops when the stimulus ends is
stimulus-driven, not a burst that terminated on its own.  Clusters over
8 spikes additionally need a fast mean ISI (≤ 6 ms, i.e. ≥ 167 Hz), which
admits the ~15-spike TRN rebound burst (Huguenard & Prince 1992,
J. Neurosci. 12:3804) and excludes long sustained trains.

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
import math
from typing import TYPE_CHECKING

import numpy as np

from neuroclamp.analysis.ap_metrics import (
    APAnalysisResult,
    analyze_aps_from_result,
)
from neuroclamp.analysis.units import HZ, MS, UNITLESS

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

#: Smallest allowed ``min_spikes_per_burst``.  A burst is defined by the short
#: intervals between its spikes, so it needs at least two spikes; a lone spike
#: has no interval and is never a burst.
_MIN_SPIKES_PER_BURST_FLOOR: int = 2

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

#: Maximum ISI (ms) for a default-fixed cluster to be a candidate burst.
#: 12 ms ≈ 83 Hz sits above the textbook tonic-firing range (Purkinje
#: ~50 Hz; Raman & Bean 1999) and well above burst-mode ISIs (TC LTS
#: 200–500 Hz / 2–5 ms; STN rebound >100 Hz / <10 ms; McCormick &
#: Huguenard 1992 J. Neurophysiol. 68:1384; Beurrier et al. 1999
#: J. Neurosci. 19:599).  Tonic trains inside this cap are rejected by the
#: quiescence test (:data:`_BURST_QUIESCENCE_RATIO`), not by the cap.
_TIGHT_CLUSTER_MAX_ISI_MS: float = 12.0

#: Maximum ISI count for a cluster that needs no further checks beyond the
#: quiescence test.  Real LTS-style bursts top out at 7–8 spikes (TC LTS
#: 3–7 spikes; STN rebound 3–8 spikes), i.e. ≤7 ISIs.  Longer clusters must
#: also be fast (:data:`_LTS_MAX_INTRA_BURST_ISI_MS`), which keeps long
#: sustained trains out even when they happen to be set apart by silence.
_TIGHT_CLUSTER_MAX_ISIS: int = 7

#: Minimum ratio of the silence on each side of a cluster to the cluster's
#: mean intra-cluster ISI for the cluster to count as a burst.  A burst is
#: set apart from its surroundings by quiet much longer than its own ISIs;
#: tonic firing is not.  Measured bounds on the preset protocols, for
#: clusters with a spike on either side: the highest ratio
#: that must not burst is 2.9 (a Purkinje spike pair after release from
#: hyperpolarization) and Purkinje F-I sweeps stay at or below 2.0; the
#: lowest that must burst is 3.6 (thalamic relay F-I onset burst), then
#: 9 (TRN rebound).
_BURST_QUIESCENCE_RATIO: float = 3.5

#: Maximum mean intra-burst ISI (ms) for a cluster of more than
#: :data:`_TIGHT_CLUSTER_MAX_ISIS` + 1 spikes to qualify as an LTS rebound.
#: 6 ms (~167 Hz) sits squarely in the LTS burst range (TRN: 200–600 Hz;
#: Huguenard & Prince 1992, J. Neurosci. 12:3804) while excluding slower
#: sustained trains.
_LTS_MAX_INTRA_BURST_ISI_MS: float = 6.0

#: Minimum silence (ms) required where a cluster touches a recording edge,
#: and so has no neighboring spike to measure against.  It applies after
#: the last spike of any cluster (a recording can end mid-train) and before
#: the first spike of an oversized cluster.  A short cluster at the start of
#: the recording is judged by the ratio alone, because thalamic relay onset
#: bursts begin 13–19 ms into F-I runs.  The first spontaneous Purkinje
#: spike comes 6.6 ms in, and a TRN rebound in the Hyperpolarization Steps
#: protocol has more than 1 s of silence before it, so 30 ms separates the
#: two.
_EDGE_QUIESCENCE_MIN_MS: float = 30.0


@dataclasses.dataclass(frozen=True)
class BurstMetrics:
    """Metrics for a single detected burst.

    Attributes:
        index: Zero-based burst number within the trace.
        start_time: Peak time of the first spike in the burst (ms).
        end_time: Peak time of the last spike in the burst (ms).
        duration: ``end_time - start_time`` (ms).
        spike_count: Number of spikes contained in the burst; at least 2.
        intra_burst_frequency: Mean firing rate within the burst (Hz),
            computed as ``(spike_count - 1) * 1000 / duration``.  ``None``
            when the duration is zero (coincident peaks).
        mean_intra_burst_isi: Mean of the inter-spike intervals inside the
            burst (ms).  ``None`` when the duration is zero.
    """

    index: int = dataclasses.field(metadata=UNITLESS)
    start_time: float = dataclasses.field(metadata=MS)
    end_time: float = dataclasses.field(metadata=MS)
    duration: float = dataclasses.field(metadata=MS)
    spike_count: int = dataclasses.field(metadata=UNITLESS)
    intra_burst_frequency: float | None = dataclasses.field(metadata=HZ)
    mean_intra_burst_isi: float | None = dataclasses.field(metadata=MS)


@dataclasses.dataclass(frozen=True)
class _Cluster:
    """A candidate burst with the silence on each side of it.

    Attributes:
        burst: Metrics of the candidate burst.
        gap_before_ms: The ISI (ms) between the previous spike and the first
            spike of the cluster, or ``None`` when the cluster starts the
            spike list.
        gap_after_ms: The ISI (ms) between the last spike of the cluster and
            the next spike, or ``None`` when the cluster ends the spike list.
    """

    burst: BurstMetrics
    gap_before_ms: float | None
    gap_after_ms: float | None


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
            (total burst duration over the recording window length).
            ``None`` when no bursts were detected.
        isi_threshold: The inter-spike interval threshold (ms) used to
            separate intra-burst ISIs from inter-burst gaps.  Always set,
            even when no bursts were detected, so downstream consumers can
            display the threshold that was applied.
        threshold_method: How :attr:`isi_threshold` was determined.  One
            of ``"auto-histogram"``, ``"default-fixed"``, or ``"user"``.
            ``"default-fixed"`` carries the tight-cluster intra-burst cap
            (12 ms): the grouper forms a candidate cluster from every
            contiguous run of ISIs inside that cap.  Candidates are subject to the
            quiescence test (see :func:`analyze_bursts`): a cluster is a
            burst only when quiet sets it apart on both sides, otherwise
            its spikes are counted as unburst.
    """

    burst_count: int = dataclasses.field(metadata=UNITLESS)
    bursts: list[BurstMetrics]
    unburst_spike_count: int = dataclasses.field(metadata=UNITLESS)
    mean_spikes_per_burst: float | None = dataclasses.field(metadata=UNITLESS)
    mean_intra_burst_frequency: float | None = dataclasses.field(metadata=HZ)
    mean_inter_burst_interval: float | None = dataclasses.field(metadata=MS)
    duty_cycle: float | None = dataclasses.field(metadata=UNITLESS)
    isi_threshold: float = dataclasses.field(metadata=MS)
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
) -> tuple[list[_Cluster], int]:
    """Walk the spike list and partition spikes into candidate bursts.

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
        Tuple ``(clusters, unburst_spike_count)``.  ``clusters`` lists the
        candidate bursts in chronological order, each with the ISIs that
        opened and closed it (``None`` at the ends of the spike list);
        ``unburst_spike_count`` is the number of spikes that were dropped
        from short candidate groups.
    """
    clusters: list[_Cluster] = []
    unburst = 0

    n_spikes = len(peak_times)
    if n_spikes == 0:
        return clusters, 0

    # Walk through ISIs, breaking groups whenever an ISI exceeds threshold.
    # Groups are closed both when an inter-burst gap is found and at the
    # end of the spike list.  A 0-ISI single-spike trace falls through to
    # the "close the final group" line and is handled there.
    group_start = 0  # index into peak_times of the first spike in the group
    group_isis: list[float] = []
    gap_before: float | None = None

    def _close_group(end_idx: int, gap_after: float | None) -> None:
        """Finalize the current candidate group ending at ``end_idx``.

        Promotes the group to a :class:`_Cluster` when its spike count
        meets ``min_spikes_per_burst``; otherwise its spikes are added to
        the running unburst count.

        Args:
            end_idx: Index (in ``peak_times``) of the last spike in the group.
            gap_after: The ISI (ms) that closed this group, or ``None`` when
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
            burst = BurstMetrics(
                index=len(clusters),
                start_time=start_t,
                end_time=end_t,
                duration=duration,
                spike_count=spike_count,
                intra_burst_frequency=freq,
                mean_intra_burst_isi=mean_isi,
            )
            clusters.append(_Cluster(burst, gap_before, gap_after))
        else:
            unburst += spike_count

    for i, isi in enumerate(isis):
        if isi <= threshold_ms:
            group_isis.append(float(isi))
        else:
            _close_group(i, float(isi))
            group_start = i + 1
            group_isis = []
            gap_before = float(isi)

    # Close the final group at the last spike; no following ISI exists.
    _close_group(n_spikes - 1, None)

    return clusters, unburst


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
            Defaults to 0 for a trace with no spikes.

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
        isi_threshold=isi_threshold_ms,
        threshold_method=threshold_method,
    )


def _is_isolated_cluster(
    cluster: _Cluster,
    recording_window_ms: tuple[float, float],
    stimulus_window_ms: tuple[float, float] | None = None,
) -> bool:
    """Return True when quiet sets a candidate cluster apart on both sides.

    The silence before the first spike and after the last spike must each be
    at least :data:`_BURST_QUIESCENCE_RATIO` times the cluster's mean ISI.
    Where the cluster touches a recording edge, the distance from the peak to
    that edge stands in for the silence.  At the end edge the silence must
    also be at least :data:`_EDGE_QUIESCENCE_MIN_MS`, because a recording can
    end mid-train.  A cluster of more than :data:`_TIGHT_CLUSTER_MAX_ISIS` + 1
    spikes must also have a mean ISI of at most
    :data:`_LTS_MAX_INTRA_BURST_ISI_MS` and, at the start edge, at least
    :data:`_EDGE_QUIESCENCE_MIN_MS` of silence before it.  A cluster whose
    last spike falls inside the stimulus window must also end at least
    ``max(ratio * mean ISI, _EDGE_QUIESCENCE_MIN_MS)`` before the stimulus
    ends: a train that stops because the stimulus ended is stimulus-driven,
    not a burst that terminated on its own.  Stimulus onset is deliberately
    not an edge, because low-threshold bursts start within a few
    milliseconds of a step's onset, and a rebound burst follows the stimulus
    and is unaffected.  A cluster with no measurable ISI (coincident peaks)
    cannot be shown to stand apart and is rejected.

    Args:
        cluster: The candidate cluster to evaluate.
        recording_window_ms: ``(start, end)`` of the recording (ms).
        stimulus_window_ms: ``(start, end)`` of the stimulus (ms), or
            ``None`` when it is not known.

    Returns:
        ``True`` when the cluster should be reported as a burst.
    """
    burst = cluster.burst
    mean_isi = burst.mean_intra_burst_isi
    if mean_isi is None:
        return False
    window_start, window_end = recording_window_ms
    oversized = burst.spike_count > _TIGHT_CLUSTER_MAX_ISIS + 1
    if oversized and mean_isi > _LTS_MAX_INTRA_BURST_ISI_MS:
        return False
    required = _BURST_QUIESCENCE_RATIO * mean_isi

    if cluster.gap_before_ms is not None:
        before = cluster.gap_before_ms
    else:
        before = burst.start_time - window_start
        if oversized and before < _EDGE_QUIESCENCE_MIN_MS:
            return False
    if before < required:
        return False

    if cluster.gap_after_ms is not None:
        after = cluster.gap_after_ms
    else:
        after = window_end - burst.end_time
        if after < _EDGE_QUIESCENCE_MIN_MS:
            return False
    if after < required:
        return False

    if stimulus_window_ms is not None:
        stim_start, stim_end = stimulus_window_ms
        if stim_start <= burst.end_time <= stim_end:
            return stim_end - burst.end_time >= max(required, _EDGE_QUIESCENCE_MIN_MS)
    return True


def _checked_window(window_ms: tuple[float, float], name: str) -> tuple[float, float]:
    """Return a ``(start, end)`` window as floats after validating it.

    Args:
        window_ms: ``(start, end)`` in ms.
        name: Argument name for the error message.

    Returns:
        The window as a pair of floats.

    Raises:
        ValueError: If an end is not finite or the end is before the start.
    """
    start, end = float(window_ms[0]), float(window_ms[1])
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"{name} must be finite, got ({start}, {end})")
    if end < start:
        raise ValueError(f"{name} end ({end}) is before its start ({start})")
    return start, end


def analyze_bursts(
    ap_result: APAnalysisResult,
    *,
    recording_window_ms: tuple[float, float],
    stimulus_window_ms: tuple[float, float] | None = None,
    isi_threshold_ms: float | None = None,
    min_spikes_per_burst: int = _DEFAULT_MIN_SPIKES_PER_BURST,
) -> BurstAnalysisResult:
    """Group detected spikes into bursts and compute burst metrics.

    Args:
        ap_result: AP analysis from :func:`~neuroclamp.analysis.analyze_aps`.
            Provides the spike list and ISIs that drive grouping.
        recording_window_ms: ``(start, end)`` of the recording (ms),
            typically ``(time[0], time[-1])``.  Its length is the denominator
            of :attr:`BurstAnalysisResult.duty_cycle`, and its ends stand in
            for the missing neighbor when a cluster touches the start or end
            of the recording.
        stimulus_window_ms: Optional ``(start, end)`` of the stimulus (ms).
            On the default-fixed path, a cluster whose last spike falls
            inside the window must end at least
            ``max(ratio * mean ISI, _EDGE_QUIESCENCE_MIN_MS)`` before the
            stimulus ends, so that a train that stops when the stimulus
            ends is not reported as a burst.  The stimulus start is not an
            edge, so onset bursts are kept, and bursts that follow the
            stimulus are unaffected.  ``None`` applies no stimulus rule.
        isi_threshold_ms: Optional user-supplied threshold (ms).  When
            ``None``, the function attempts a histogram-based auto-detect.
            If auto-detect cannot find a bimodal split it returns method
            ``"default-fixed"`` with threshold
            :data:`_TIGHT_CLUSTER_MAX_ISI_MS` (12 ms): contiguous runs of
            ISIs at or below this form candidate clusters, longer ISIs end
            them.  On this path a cluster is reported as a burst only when
            quiet sets it apart on both sides: the silence before its first
            spike and after its last spike must each be at least
            :data:`_BURST_QUIESCENCE_RATIO` times its mean ISI.  Where the
            cluster touches a recording edge, the distance to that edge is
            used; at the end edge it must also be at least
            :data:`_EDGE_QUIESCENCE_MIN_MS`.  Clusters of more than
            :data:`_TIGHT_CLUSTER_MAX_ISIS` + 1 spikes also need a mean ISI of
            at most 6 ms and at least :data:`_EDGE_QUIESCENCE_MIN_MS` of
            silence before them at the start edge.  Steady tonic firing
            therefore has no bursts.  A remaining limit: a step-driven train
            that stops well before the stimulus ends (for example, in
            depolarization block) can still pass when it is short.
            Caller-supplied (``"user"``) and histogram-derived
            (``"auto-histogram"``) thresholds skip these checks.  Spikes
            outside ``recording_window_ms`` give negative edge distances, so
            a cluster touching an edge they overshoot is rejected on the
            default-fixed path.
        min_spikes_per_burst: Minimum spike count for a group to count as a
            burst; at least 2, since a burst is defined by the intervals
            between its spikes.  Defaults to 2; isolated spikes are tracked
            via :attr:`BurstAnalysisResult.unburst_spike_count`.

    Returns:
        A :class:`BurstAnalysisResult` with per-burst and aggregate metrics.

    Raises:
        ValueError: If ``min_spikes_per_burst`` is less than 2, or an end of
            ``recording_window_ms`` or ``stimulus_window_ms`` is not finite
            or is before its start.
    """
    if min_spikes_per_burst < _MIN_SPIKES_PER_BURST_FLOOR:
        raise ValueError(
            f"min_spikes_per_burst must be at least {_MIN_SPIKES_PER_BURST_FLOOR}, "
            f"got {min_spikes_per_burst}"
        )
    window_start, window_end = _checked_window(
        recording_window_ms, "recording_window_ms"
    )
    stimulus_window: tuple[float, float] | None = (
        None
        if stimulus_window_ms is None
        else _checked_window(stimulus_window_ms, "stimulus_window_ms")
    )
    window_ms = window_end - window_start

    if isi_threshold_ms is not None:
        threshold = float(isi_threshold_ms)
        method = "user"
    else:
        threshold, method = _estimate_isi_threshold(list(ap_result.isis))

    if ap_result.spike_count == 0:
        return _empty_result(threshold, method)

    # 1-spike traces fall through to the grouper, which routes the spike to
    # ``unburst_spike_count``.
    peak_times = [s.peak_time for s in ap_result.spikes]
    clusters, unburst = _group_spikes_into_bursts(
        peak_times,
        list(ap_result.isis),
        threshold,
        min_spikes_per_burst,
    )

    # In the default-fixed path a candidate cluster is a burst only when it
    # is set apart by quiet on both sides, so regular tonic firing at any
    # rate yields no bursts.  Caller-supplied (``"user"``) and
    # histogram-derived (``"auto-histogram"``) thresholds skip the check.
    survivors: list[BurstMetrics] = []
    for cluster in clusters:
        if method == "default-fixed" and not _is_isolated_cluster(
            cluster, (window_start, window_end), stimulus_window
        ):
            unburst += cluster.burst.spike_count
        else:
            survivors.append(cluster.burst)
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
        return _empty_result(threshold, method, unburst)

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

    if window_ms > 0:
        duty_cycle: float | None = float(sum(b.duration for b in bursts) / window_ms)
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
        isi_threshold=threshold,
        threshold_method=method,
    )


def analyze_bursts_from_result(
    result: SimulationResult,
    *,
    stimulus_window_ms: tuple[float, float] | None = None,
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
        stimulus_window_ms: Optional ``(start, end)`` of the stimulus (ms);
            see :func:`analyze_bursts`.
        isi_threshold_ms: Optional user-supplied threshold (ms).
        min_spikes_per_burst: Minimum spike count for a burst; at least 2.
        dvdt_threshold: dV/dt threshold passed to spike detection (mV/ms).
        min_spike_height: Minimum peak voltage for spike detection (mV), and
            the level the voltage must fall below between two spikes.

    Returns:
        A :class:`BurstAnalysisResult`.

    Raises:
        ValueError: If ``min_spikes_per_burst`` is less than 2, or
            ``stimulus_window_ms`` is invalid; see :func:`analyze_bursts`.
    """
    ap_result = analyze_aps_from_result(
        result,
        dvdt_threshold=dvdt_threshold,
        min_spike_height=min_spike_height,
    )
    time = result["time"]
    window = (float(time[0]), float(time[-1])) if len(time) > 0 else (0.0, 0.0)
    return analyze_bursts(
        ap_result,
        recording_window_ms=window,
        stimulus_window_ms=stimulus_window_ms,
        isi_threshold_ms=isi_threshold_ms,
        min_spikes_per_burst=min_spikes_per_burst,
    )
