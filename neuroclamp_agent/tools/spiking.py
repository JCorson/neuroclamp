"""Tools that measure the spikes of a stored current-clamp run.

Each tool analyzes one run from the registry by its ID and returns compact
measurements, never the traces.  Per-sweep detail is returned only when asked
for.
"""

import numpy as np

from neuroclamp import (
    APAnalysisResult,
    BurstAnalysisResult,
    SFACurve,
    SpikeMetrics,
    analyze_aps_from_result,
    analyze_bursts_from_result,
    compute_sfa,
)
from neuroclamp.constants import ACTION_POTENTIAL, REPETITIVE_FIRING

from .._limits import MAX_LISTED_VALUES
from .._runs import (
    check_flag,
    check_sweep,
    even_indices,
    finite,
    guarded,
    load_run,
    most_spiking_sweep,
    require_current_clamp,
)
from ..registry import RunRecord
from ..results import (
    APMetricsResult,
    APSweepMetrics,
    BurstMetricsResult,
    BurstSweepMetrics,
    SFAResult,
    SFASweepMetrics,
    ToolError,
)

_SPIKING_PRESETS = (ACTION_POTENTIAL, REPETITIVE_FIRING)


def _no_spikes(message: str) -> ToolError:
    """Build the error for a sweep with too few spikes to measure.

    Args:
        message: Which sweep had too few spikes and what the analysis needs.

    Returns:
        The error.
    """
    return ToolError(
        "no_spikes",
        f"{message}  Inject more current, for example with the "
        "'Repetitive Firing' protocol preset or a larger max_stimulus.",
        suggested_protocol_presets=_SPIKING_PRESETS,
    )


def _mean(values: list[float]) -> float | None:
    """Return the mean of measurements.

    Args:
        values: The measurements.

    Returns:
        The mean, or ``None`` when there are none or it is not finite.
    """
    return finite(float(np.mean(values))) if values else None


def _ahp_minima(spikes: list[SpikeMetrics]) -> list[float]:
    """Return the after-hyperpolarization minimum of each spike that has one.

    Args:
        spikes: Spike measurements.

    Returns:
        The minima in mV.
    """
    return [s.ahp_depth for s in spikes if s.ahp_depth is not None]


def _ap_sweep(
    record: RunRecord, index: int, analysis: APAnalysisResult
) -> APSweepMetrics:
    """Convert the AP analysis of one sweep to its record.

    Args:
        record: The run.
        index: Position of the sweep.
        analysis: AP analysis of the sweep.

    Returns:
        The sweep's measurements.
    """
    return APSweepMetrics(
        sweep_index=index,
        stimulus_ua_per_cm2=record.summary.sweeps[index].stimulus,
        spike_count=analysis.spike_count,
        mean_threshold_mv=finite(analysis.mean_threshold_voltage),
        mean_peak_mv=finite(analysis.mean_peak_voltage),
        mean_rise_time_ms=finite(analysis.mean_rise_time),
        mean_half_width_ms=finite(analysis.mean_half_width),
        mean_ahp_minimum_mv=finite(analysis.mean_ahp_depth),
        mean_isi_ms=finite(analysis.mean_isi),
        firing_rate_hz=finite(analysis.firing_rate),
    )


def _analyze_sweeps(
    record: RunRecord, indices: list[int]
) -> list[APAnalysisResult] | ToolError:
    """Detect and measure the spikes of some sweeps of a run.

    Args:
        record: The run.
        indices: The sweeps to analyze.

    Returns:
        One AP analysis per sweep, or the error the analysis raised.
    """
    return guarded(
        lambda: [analyze_aps_from_result(record.results[i]) for i in indices]
    )


def ap_metrics(
    run_id: str, sweep: int | None = None, per_sweep: bool = False
) -> APMetricsResult | ToolError:
    """Measure action-potential shape in a current-clamp run.

    Spikes are detected where dV/dt exceeds 20 mV/ms and the peak exceeds
    -20 mV.  With several sweeps the spikes of all of them are pooled, which
    suits a question about spike shape; ask for one sweep to also get its
    inter-spike interval and firing rate.

    Args:
        run_id: ID of a current-clamp run, from ``run_current_clamp``.
        sweep: Sweep to analyze, from 0; every sweep when left out.
        per_sweep: Also return the measurements of each analyzed sweep.

    Returns:
        Mean threshold, peak, rise time, half-width and after-hyperpolarization
        minimum, with the spike count; or an error, such as ``no_spikes`` when
        the analyzed sweeps did not fire.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = require_current_clamp(
        record, "Action-potential analysis", *_SPIKING_PRESETS
    ) or check_flag("per_sweep", per_sweep)
    if error is not None:
        return error
    if sweep is None:
        indices = list(range(record.summary.sweep_count))
    else:
        checked = check_sweep(record, sweep)
        if isinstance(checked, ToolError):
            return checked
        indices = [checked]

    analyses = _analyze_sweeps(record, indices)
    if isinstance(analyses, ToolError):
        return analyses
    spikes = [spike for analysis in analyses for spike in analysis.spikes]
    if not spikes:
        which = f"sweep {indices[0]}" if len(indices) == 1 else "any sweep"
        return _no_spikes(f"No spikes were detected in {which} of run {run_id!r}.")

    single = analyses[0] if len(indices) == 1 else None
    notes = list(record.summary.notes)
    if single is None:
        notes.append(
            f"Spikes of {len(indices)} sweeps are pooled; give sweep for one "
            "sweep's inter-spike interval and firing rate."
        )
    return APMetricsResult(
        run_id=run_id,
        sweep_indices=tuple(indices),
        spike_count=len(spikes),
        mean_threshold_mv=_mean([s.threshold_voltage for s in spikes]),
        mean_peak_mv=_mean([s.peak_voltage for s in spikes]),
        mean_rise_time_ms=_mean([s.rise_time for s in spikes]),
        mean_half_width_ms=_mean([s.half_width for s in spikes]),
        mean_ahp_minimum_mv=_mean(_ahp_minima(spikes)),
        mean_isi_ms=None if single is None else finite(single.mean_isi),
        firing_rate_hz=None if single is None else finite(single.firing_rate),
        per_sweep=tuple(
            _ap_sweep(record, index, analysis)
            for index, analysis in zip(indices, analyses)
        )
        if per_sweep
        else None,
        notes=tuple(notes),
    )


def _sfa_sweep(
    record: RunRecord, index: int, analysis: APAnalysisResult, curve: SFACurve
) -> SFASweepMetrics:
    """Convert the adaptation curve of one sweep to its record.

    Args:
        record: The run.
        index: Position of the sweep.
        analysis: AP analysis of the sweep.
        curve: Its adaptation curve.

    Returns:
        The sweep's adaptation.
    """
    frequencies = curve.instantaneous_frequencies
    return SFASweepMetrics(
        sweep_index=index,
        stimulus_ua_per_cm2=record.summary.sweeps[index].stimulus,
        spike_count=analysis.spike_count,
        adaptation_index=float(curve.adaptation_index),
        first_instantaneous_frequency_hz=float(frequencies[0]),
        last_instantaneous_frequency_hz=float(frequencies[-1]),
    )


def sfa(
    run_id: str,
    sweep: int | None = None,
    per_sweep: bool = False,
    include_frequencies: bool = False,
) -> SFAResult | ToolError:
    """Measure spike-frequency adaptation in a current-clamp run.

    Adaptation compares the instantaneous frequency (``1000 / ISI``) of the
    first and last spike pairs of a sweep.  A sweep needs at least two spikes;
    a long suprathreshold step such as the 'Repetitive Firing' protocol preset
    gives the clearest measure.

    Args:
        run_id: ID of a current-clamp run, from ``run_current_clamp``.
        sweep: Sweep to analyze, from 0; the sweep with the most spikes when
            left out.
        per_sweep: Also return the adaptation of every sweep with at least two
            spikes.
        include_frequencies: Also return the analyzed sweep's instantaneous
            frequencies, at most 100.

    Returns:
        The adaptation index and the first and last instantaneous frequency;
        or an error, such as ``no_spikes`` when the sweep has fewer than two
        spikes.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = (
        require_current_clamp(record, "Spike-frequency adaptation", *_SPIKING_PRESETS)
        or check_flag("per_sweep", per_sweep)
        or check_flag("include_frequencies", include_frequencies)
    )
    if error is not None:
        return error
    if sweep is None:
        selected = most_spiking_sweep(record)
    else:
        checked = check_sweep(record, sweep)
        if isinstance(checked, ToolError):
            return checked
        selected = checked

    indices = list(range(record.summary.sweep_count)) if per_sweep else [selected]
    analyses = _analyze_sweeps(record, indices)
    if isinstance(analyses, ToolError):
        return analyses
    curves = {
        index: (analysis, curve)
        for index, analysis in zip(indices, analyses)
        if (curve := compute_sfa(analysis)) is not None
    }
    if selected not in curves:
        return _no_spikes(
            f"Sweep {selected} of run {run_id!r} has fewer than two spikes, so it "
            "has no inter-spike interval to measure adaptation from."
        )

    analysis, curve = curves[selected]
    notes = list(record.summary.notes)
    frequencies = None
    if include_frequencies:
        values = curve.instantaneous_frequencies
        picked = even_indices(len(values), MAX_LISTED_VALUES)
        frequencies = tuple(float(values[i]) for i in picked)
        if len(picked) < len(values):
            notes.append(
                f"{len(values)} instantaneous frequencies were thinned to "
                f"{len(picked)} evenly spaced ones."
            )
    return SFAResult(
        run_id=run_id,
        selected=_sfa_sweep(record, selected, analysis, curve),
        instantaneous_frequencies_hz=frequencies,
        per_sweep=tuple(
            _sfa_sweep(record, index, *curves[index])
            for index in indices
            if index in curves
        )
        if per_sweep
        else None,
        notes=tuple(notes),
    )


def _analyze_bursts(
    record: RunRecord, indices: list[int], threshold_ms: float | None
) -> list[BurstAnalysisResult] | ToolError:
    """Detect the bursts of some sweeps of a run.

    Args:
        record: The run.
        indices: The sweeps to analyze.
        threshold_ms: Inter-spike interval in ms that separates bursts, or
            ``None`` to choose it from each sweep's intervals.

    Returns:
        One burst analysis per sweep, or the error the analysis raised.
    """
    return guarded(
        lambda: [
            analyze_bursts_from_result(record.results[i], isi_threshold_ms=threshold_ms)
            for i in indices
        ]
    )


def _burst_sweep(
    record: RunRecord, index: int, analysis: BurstAnalysisResult
) -> BurstSweepMetrics:
    """Convert the burst analysis of one sweep to its record.

    Args:
        record: The run.
        index: Position of the sweep.
        analysis: Burst analysis of the sweep.

    Returns:
        The sweep's bursts.
    """
    starts = [burst.start_time for burst in analysis.bursts]
    return BurstSweepMetrics(
        sweep_index=index,
        stimulus_ua_per_cm2=record.summary.sweeps[index].stimulus,
        spike_count=record.summary.sweeps[index].spike_count or 0,
        burst_count=analysis.burst_count,
        unburst_spike_count=analysis.unburst_spike_count,
        burst_start_times_ms=tuple(
            float(starts[i]) for i in even_indices(len(starts), MAX_LISTED_VALUES)
        ),
        mean_spikes_per_burst=finite(analysis.mean_spikes_per_burst),
        mean_intra_burst_frequency_hz=finite(analysis.mean_intra_burst_frequency),
        mean_inter_burst_interval_ms=finite(analysis.mean_inter_burst_interval),
        duty_cycle_fraction=finite(analysis.duty_cycle),
        isi_threshold_ms=float(analysis.isi_threshold_ms),
        threshold_method=analysis.threshold_method,
    )


def burst_metrics(
    run_id: str,
    sweep: int | None = None,
    isi_threshold_ms: float | None = None,
    per_sweep: bool = False,
) -> BurstMetricsResult | ToolError:
    """Detect bursts of spikes in a current-clamp run.

    Spikes closer together than an inter-spike-interval threshold are grouped
    into bursts.  The threshold is chosen from the sweep's interval histogram
    unless given.  Use it for questions such as whether a cell fires a rebound
    burst after hyperpolarization ('Hyperpolarization Steps') or bursts during
    a depolarizing step.

    Args:
        run_id: ID of a current-clamp run, from ``run_current_clamp``.
        sweep: Sweep to analyze, from 0; the sweep with the most spikes when
            left out.
        isi_threshold_ms: Inter-spike interval in ms below which spikes belong
            to one burst; chosen automatically when left out.
        per_sweep: Also return the bursts of every sweep.

    Returns:
        The burst count, spikes per burst, intra-burst frequency, burst start
        times and duty cycle; or an error, such as ``no_spikes`` when the
        sweep has fewer than two spikes.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = require_current_clamp(
        record, "Burst analysis", *_SPIKING_PRESETS
    ) or check_flag("per_sweep", per_sweep)
    if error is not None:
        return error
    if isi_threshold_ms is not None and (
        isinstance(isi_threshold_ms, bool)
        or not isinstance(isi_threshold_ms, int | float)
        or not 0 < isi_threshold_ms < float("inf")
    ):
        return ToolError(
            "invalid_argument", "isi_threshold_ms must be a positive number."
        )
    if sweep is None:
        selected = most_spiking_sweep(record)
    else:
        checked = check_sweep(record, sweep)
        if isinstance(checked, ToolError):
            return checked
        selected = checked
    if (record.summary.sweeps[selected].spike_count or 0) < 2:
        return _no_spikes(
            f"Sweep {selected} of run {run_id!r} has fewer than two spikes, so it "
            "cannot contain a burst."
        )

    indices = list(range(record.summary.sweep_count)) if per_sweep else [selected]
    threshold = None if isi_threshold_ms is None else float(isi_threshold_ms)
    analyses = _analyze_bursts(record, indices, threshold)
    if isinstance(analyses, ToolError):
        return analyses
    sweeps = {
        index: _burst_sweep(record, index, analysis)
        for index, analysis in zip(indices, analyses)
    }
    notes = list(record.summary.notes)
    if any(analysis.burst_count > MAX_LISTED_VALUES for analysis in analyses):
        notes.append(
            f"Burst start times are thinned to {MAX_LISTED_VALUES} evenly spaced "
            "ones where a sweep has more bursts."
        )
    return BurstMetricsResult(
        run_id=run_id,
        selected=sweeps[selected],
        per_sweep=tuple(sweeps.values()) if per_sweep else None,
        notes=tuple(notes),
    )
