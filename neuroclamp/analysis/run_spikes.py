"""Run-level spike analysis of a :class:`~neuroclamp.ClampRun`.

Each function takes a current-clamp run and uses the run's own time axis and
protocol timing, so no windows or durations are passed alongside it.

Data classes:
    RunAPAnalysisResult: Action potential metrics pooled over a run's sweeps.
    RunSFAAnalysisResult: Spike-frequency adaptation of one sweep of a run.
    RunBurstAnalysisResult: Burst analysis of one sweep of a run.
    SpontaneousFiringResult: Whether a neuron fires before the stimulus.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, SupportsIndex

import numpy as np

from neuroclamp.analysis._run_checks import (
    _check_sweep,
    _check_sweeps,
    _require_current_clamp,
)
from neuroclamp.analysis.ap_metrics import (
    APAnalysisResult,
    _count_spikes_before,
    analyze_aps,
)
from neuroclamp.analysis.burst_metrics import (
    _DEFAULT_MIN_SPIKES_PER_BURST,
    BurstAnalysisResult,
    analyze_bursts,
)
from neuroclamp.analysis.sfa import SFACurve, compute_sfa
from neuroclamp.analysis.units import HZ, MS, MV, UNITLESS

if TYPE_CHECKING:
    from neuroclamp.runs import ClampRun


@dataclasses.dataclass(frozen=True)
class RunAPAnalysisResult:
    """Action potential metrics of a run, pooled over the chosen sweeps.

    Attributes:
        sweep_indices: The analyzed sweeps, in the order given.
        per_sweep: The analysis of each sweep, aligned with ``sweep_indices``.
        spike_count: Number of spikes in all the analyzed sweeps.
        mean_threshold_voltage: Mean threshold voltage over all spikes (mV),
            or ``None`` when there are no spikes.
        mean_peak_voltage: Mean peak voltage over all spikes (mV), or
            ``None`` when there are no spikes.
        mean_rise_time: Mean rise time over all spikes (ms), or ``None`` when
            there are no spikes.
        mean_half_width: Mean half-width over all spikes (ms), or ``None``
            when there are no spikes.
        mean_ahp_depth: Mean AHP depth over the spikes that have a measurable
            trough (mV), or ``None`` when no spike has one.
        mean_isi: Mean inter-spike interval (ms) of the single analyzed
            sweep, or ``None`` when more than one sweep was analyzed or the
            sweep has fewer than two spikes.
        firing_rate: Mean firing rate (Hz) of the single analyzed sweep, or
            ``None`` under the same conditions as ``mean_isi``.
    """

    sweep_indices: list[int] = dataclasses.field(metadata=UNITLESS)
    per_sweep: list[APAnalysisResult]
    spike_count: int = dataclasses.field(metadata=UNITLESS)
    mean_threshold_voltage: float | None = dataclasses.field(metadata=MV)
    mean_peak_voltage: float | None = dataclasses.field(metadata=MV)
    mean_rise_time: float | None = dataclasses.field(metadata=MS)
    mean_half_width: float | None = dataclasses.field(metadata=MS)
    mean_ahp_depth: float | None = dataclasses.field(metadata=MV)
    mean_isi: float | None = dataclasses.field(metadata=MS)
    firing_rate: float | None = dataclasses.field(metadata=HZ)


@dataclasses.dataclass(frozen=True)
class RunSFAAnalysisResult:
    """Spike-frequency adaptation of one sweep of a run.

    Attributes:
        sweep_index: Zero-based index of the analyzed sweep.
        spike_count: Number of spikes detected in that sweep.
        curve: The sweep's instantaneous-frequency curve, or ``None`` when it
            has fewer than two spikes.
    """

    sweep_index: int = dataclasses.field(metadata=UNITLESS)
    spike_count: int = dataclasses.field(metadata=UNITLESS)
    curve: SFACurve | None


@dataclasses.dataclass(frozen=True)
class RunBurstAnalysisResult:
    """Burst analysis of one sweep of a run.

    Attributes:
        sweep_index: Zero-based index of the analyzed sweep.
        spike_count: Number of spikes detected in that sweep.
        analysis: The sweep's bursts and burst metrics.
    """

    sweep_index: int = dataclasses.field(metadata=UNITLESS)
    spike_count: int = dataclasses.field(metadata=UNITLESS)
    analysis: BurstAnalysisResult


@dataclasses.dataclass(frozen=True)
class SpontaneousFiringResult:
    """Whether a neuron fires on its own before the stimulus begins.

    Attributes:
        fires_spontaneously: ``True`` when at least one checked sweep has a
            spike before the stimulus window.
        stimulus_start: Start of the stimulus window (ms); spikes whose
            threshold time is earlier count as spontaneous.
        sweep_indices: The checked sweeps, in the order given.
        spike_counts: Number of spikes before the stimulus in each checked
            sweep, aligned with ``sweep_indices``.
    """

    fires_spontaneously: bool
    stimulus_start: float = dataclasses.field(metadata=MS)
    sweep_indices: list[int] = dataclasses.field(metadata=UNITLESS)
    spike_counts: list[int] = dataclasses.field(metadata=UNITLESS)


def _analyze_sweeps(
    run: ClampRun,
    indices: Sequence[int],
    dvdt_threshold: float,
    min_spike_height: float,
) -> list[APAnalysisResult]:
    """Detect spikes in each of a run's sweeps.

    Args:
        run: The run whose results are analyzed.
        indices: Zero-based indices of the sweeps to analyze.
        dvdt_threshold: dV/dt threshold for spike onset (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        One :class:`APAnalysisResult` per index, in the order given.
    """
    time = run.results["time"]
    voltage = run.results["voltage"]
    return [
        analyze_aps(
            time[i],
            voltage[i],
            dvdt_threshold=dvdt_threshold,
            min_spike_height=min_spike_height,
        )
        for i in indices
    ]


def _every_sweep_aps(
    run: ClampRun, ap_results: RunAPAnalysisResult | None
) -> list[APAnalysisResult]:
    """Return the spike analysis of every sweep of a run, in sweep order.

    Args:
        run: The run whose sweeps are analyzed.
        ap_results: The run's spike analysis from :func:`analyze_run_aps` over
            every sweep, to reuse instead of detecting spikes again, or
            ``None`` to detect them with :func:`analyze_run_aps`'s default
            thresholds.

    Returns:
        One :class:`APAnalysisResult` per sweep, in sweep order.

    Raises:
        ValueError: If ``ap_results`` does not cover every sweep of the run in
            order.
    """
    if ap_results is None:
        return analyze_run_aps(run).per_sweep
    indices = list(range(run.protocol.n_sweeps))
    if ap_results.sweep_indices != indices:
        raise ValueError(
            "ap_results must cover every sweep of the run in order, as "
            f"analyze_run_aps(run) gives; it covers sweeps "
            f"{ap_results.sweep_indices} of {indices}."
        )
    return list(ap_results.per_sweep)


def _mean_or_none(values: list[float]) -> float | None:
    """Return the mean of a list of values, or ``None`` when it is empty.

    Args:
        values: The values to average.

    Returns:
        The mean as a ``float``, or ``None`` for an empty list.
    """
    return float(np.mean(values)) if values else None


def analyze_run_aps(
    run: ClampRun,
    sweeps: Iterable[SupportsIndex] | None = None,
    *,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> RunAPAnalysisResult:
    """Extract action potential metrics from the sweeps of a current-clamp run.

    Spikes are detected in each chosen sweep with :func:`analyze_aps`. The
    per-spike means are taken over all the spikes of all the chosen sweeps,
    so every spike counts once; the AHP mean uses only the spikes with a
    measurable trough.

    ``mean_isi`` and ``firing_rate`` are reported only when exactly one sweep
    is chosen. Sweeps of a family are driven at different currents, so
    intervals pooled across them would mix different firing rates into one
    number that describes none of them.

    Args:
        run: A current-clamp run.
        sweeps: Zero-based indices of the sweeps to analyze, in the order
            wanted, or ``None`` for every sweep.
        dvdt_threshold: dV/dt threshold for spike onset (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        A :class:`RunAPAnalysisResult`.

    Raises:
        ValueError: If the run is not a current-clamp run, or ``sweeps`` is
            empty, repeats a sweep or has an index outside the run.
        TypeError: If ``sweeps`` is a single index rather than a collection
            of indices, or a sweep index is not an integer.
    """
    _require_current_clamp(run, "analyze_run_aps")
    indices = _check_sweeps(run, sweeps)
    per_sweep = _analyze_sweeps(run, indices, dvdt_threshold, min_spike_height)
    spikes = [spike for ap in per_sweep for spike in ap.spikes]

    single = per_sweep[0] if len(per_sweep) == 1 else None
    return RunAPAnalysisResult(
        sweep_indices=indices,
        per_sweep=per_sweep,
        spike_count=len(spikes),
        mean_threshold_voltage=_mean_or_none([s.threshold_voltage for s in spikes]),
        mean_peak_voltage=_mean_or_none([s.peak_voltage for s in spikes]),
        mean_rise_time=_mean_or_none([s.rise_time for s in spikes]),
        mean_half_width=_mean_or_none([s.half_width for s in spikes]),
        mean_ahp_depth=_mean_or_none(
            [s.ahp_depth for s in spikes if s.ahp_depth is not None]
        ),
        mean_isi=single.mean_isi if single is not None else None,
        firing_rate=single.firing_rate if single is not None else None,
    )


def _most_spiking_sweep(per_sweep: Sequence[APAnalysisResult]) -> int:
    """Return the position of the sweep with the most spikes.

    Args:
        per_sweep: The spike analysis of each sweep, in sweep order.

    Returns:
        The position of the sweep with the most spikes. A tie goes to the
        later sweep, which has the stronger stimulus in an ascending family;
        when no sweep fires, it is the last sweep.
    """
    counts = [ap.spike_count for ap in per_sweep]
    return max(range(len(counts)), key=lambda i: (counts[i], i))


def _select_sweep(
    run: ClampRun,
    sweep: SupportsIndex | None,
    dvdt_threshold: float,
    min_spike_height: float,
) -> tuple[int, APAnalysisResult]:
    """Choose one sweep of a run and detect its spikes.

    Args:
        run: A current-clamp run.
        sweep: Zero-based index of the sweep, or ``None`` to detect spikes in
            every sweep and take the one with the most.
        dvdt_threshold: dV/dt threshold for spike onset (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        The sweep index and that sweep's spike analysis.
    """
    if sweep is not None:
        index = _check_sweep(run, sweep)
        (ap,) = _analyze_sweeps(run, [index], dvdt_threshold, min_spike_height)
        return index, ap
    indices = _check_sweeps(run, None)
    per_sweep = _analyze_sweeps(run, indices, dvdt_threshold, min_spike_height)
    best = _most_spiking_sweep(per_sweep)
    return indices[best], per_sweep[best]


def analyze_run_sfa(
    run: ClampRun,
    sweep: SupportsIndex | None = None,
    *,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> RunSFAAnalysisResult:
    """Compute spike-frequency adaptation for one sweep of a current-clamp run.

    By default the sweep is the one with the most spikes, because adaptation
    needs a train of spikes to show; a tie goes to the later sweep, and when
    no sweep fires the last sweep is used.

    Args:
        run: A current-clamp run.
        sweep: Zero-based index of the sweep to analyze, or ``None`` for the
            sweep with the most spikes.
        dvdt_threshold: dV/dt threshold for spike onset (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        A :class:`RunSFAAnalysisResult`; its ``curve`` is ``None`` when the
        sweep has fewer than two spikes.

    Raises:
        ValueError: If the run is not a current-clamp run, or ``sweep`` is
            outside the run.
        TypeError: If ``sweep`` is not an integer.
    """
    _require_current_clamp(run, "analyze_run_sfa")
    index, ap = _select_sweep(run, sweep, dvdt_threshold, min_spike_height)
    return RunSFAAnalysisResult(
        sweep_index=index,
        spike_count=ap.spike_count,
        curve=compute_sfa(ap),
    )


def analyze_run_bursts(
    run: ClampRun,
    sweep: SupportsIndex | None = None,
    *,
    isi_threshold_ms: float | None = None,
    min_spikes_per_burst: int = _DEFAULT_MIN_SPIKES_PER_BURST,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> RunBurstAnalysisResult:
    """Group the spikes of one sweep of a current-clamp run into bursts.

    By default the sweep is the one with the most spikes; a tie goes to the
    later sweep, and when no sweep fires the last sweep is used. The whole
    sweep, from its first to its last sample, is the recording window for the
    duty cycle and for the quiet checks on both sides of each cluster, and the
    protocol's stimulus window marks where a train that the stimulus drives
    ends. A sweep with no spikes or one spike has no bursts; that is a
    result, not an error.

    Args:
        run: A current-clamp run.
        sweep: Zero-based index of the sweep to analyze, or ``None`` for the
            sweep with the most spikes.
        isi_threshold_ms: ISI threshold (ms) that separates bursts, or
            ``None`` to estimate it; see
            :func:`~neuroclamp.analysis.analyze_bursts`.
        min_spikes_per_burst: Minimum spike count for a group to count as a
            burst; at least 2.
        dvdt_threshold: dV/dt threshold for spike onset (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        A :class:`RunBurstAnalysisResult`.

    Raises:
        ValueError: If the run is not a current-clamp run, ``sweep`` is
            outside the run, or ``min_spikes_per_burst`` is less than 2.
        TypeError: If ``sweep`` is not an integer.
    """
    _require_current_clamp(run, "analyze_run_bursts")
    index, ap = _select_sweep(run, sweep, dvdt_threshold, min_spike_height)
    duration_ms = run.protocol.duration_ms
    analysis = analyze_bursts(
        ap,
        recording_window_ms=(0.0, duration_ms),
        stimulus_window_ms=run.protocol.stimulus_window_ms,
        isi_threshold_ms=isi_threshold_ms,
        min_spikes_per_burst=min_spikes_per_burst,
    )
    return RunBurstAnalysisResult(
        sweep_index=index, spike_count=ap.spike_count, analysis=analysis
    )


def detect_spontaneous_firing(
    run: ClampRun,
    sweeps: Iterable[SupportsIndex] | None = None,
    *,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> SpontaneousFiringResult:
    """Detect firing in the pre-stimulus period of a current-clamp run.

    Spikes are detected over each checked sweep, and a spike is spontaneous
    when its threshold time is before the start of the stimulus window; a spike
    that crosses threshold exactly at the start is not counted.

    Only firing inside the pre-stimulus period can be seen. A slow pacemaker
    needs a pre-stimulus period longer than its interspike interval; the
    substantia nigra dopaminergic preset, for example, paces too slowly to fire
    within the short pre-stimulus periods of the protocol presets.

    Spikes are counted from the first sample, so the run should start at rest
    (see :func:`~neuroclamp.starting_state`): a run that starts away from rest
    can fire at onset, and that spike would be counted as spontaneous.

    Args:
        run: A current-clamp run with a pre-stimulus period and no injected
            current before the stimulus.
        sweeps: Zero-based indices of the sweeps to check, in the order
            wanted, or ``None`` for every sweep.
        dvdt_threshold: dV/dt threshold for spike onset (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        A :class:`SpontaneousFiringResult`.

    Raises:
        ValueError: If the run is not a current-clamp run, the pre-stimulus
            period is empty, a checked sweep injects current before the
            stimulus (so firing there would not be spontaneous), or
            ``sweeps`` is empty, repeats a sweep or has an index outside the
            run.
        TypeError: If ``sweeps`` is a single index rather than a collection
            of indices, or a sweep index is not an integer.
    """
    _require_current_clamp(run, "detect_spontaneous_firing")
    indices = _check_sweeps(run, sweeps)
    start = run.protocol.stimulus_window_ms[0]
    if start <= 0.0:
        raise ValueError(
            "detect_spontaneous_firing needs a pre-stimulus period, but the "
            "stimulus starts at the beginning of the sweep."
        )
    before = run.protocol.time_ms < start
    for i in indices:
        if np.any(run.protocol.stimulus[i, before] != 0.0):
            raise ValueError(
                f"Sweep {i} injects current before the stimulus, so firing "
                "there would not be spontaneous."
            )
    per_sweep = _analyze_sweeps(run, indices, dvdt_threshold, min_spike_height)
    counts = [_count_spikes_before(ap, start) for ap in per_sweep]
    return SpontaneousFiringResult(
        fires_spontaneously=any(counts),
        stimulus_start=start,
        sweep_indices=indices,
        spike_counts=counts,
    )
