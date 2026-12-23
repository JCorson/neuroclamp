"""Tools that analyze the spikes of a stored current-clamp run.

Each tool returns the library's counts and means over every spike.  The
per-spike, per-interval and per-burst lists are left empty unless
``per_sweep`` is set, and then each is cut to ``MAX_SPIKES_PER_SWEEP`` entries
per sweep; a note says which lists were left out or cut.
"""

import dataclasses
from collections.abc import Sequence

from neuroclamp.analysis import (
    RunAPAnalysisResult,
    RunBurstAnalysisResult,
    RunSFAAnalysisResult,
    analyze_run_aps,
    analyze_run_bursts,
    analyze_run_sfa,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
    REPETITIVE_FIRING,
)

from .._limits import MAX_SPIKES_PER_SWEEP
from ..results import AnalysisReport, ToolError
from ._analysis import analyze, check_flag, check_sweep, find_run

_CAP = MAX_SPIKES_PER_SWEEP


def _ap_metrics_trimmed(
    result: RunAPAnalysisResult, per_sweep: bool
) -> tuple[RunAPAnalysisResult, list[str]]:
    """Trim the per-spike lists of a spike analysis.

    Args:
        result: The library's analysis.
        per_sweep: Whether to keep the per-sweep detail, cut to the cap.

    Returns:
        The trimmed analysis and the notes that say what was left out.
    """
    if not per_sweep:
        note = (
            "Per-sweep spike detail is left out; set per_sweep to true for the "
            f"first {_CAP} spikes of each sweep."
        )
        has_detail = any(sweep.spikes for sweep in result.per_sweep)
        return dataclasses.replace(result, per_sweep=[]), [note] * has_detail
    notes: list[str] = []
    kept = []
    for index, sweep in zip(result.sweep_indices, result.per_sweep):
        if len(sweep.spikes) > _CAP:
            notes.append(
                f"Sweep {index}: spikes and isis are cut to the first {_CAP} of "
                f"{len(sweep.spikes)} spikes."
            )
        kept.append(
            dataclasses.replace(
                sweep, spikes=sweep.spikes[:_CAP], isis=sweep.isis[: _CAP - 1]
            )
        )
    return dataclasses.replace(result, per_sweep=kept), notes


def _sfa_trimmed(
    result: RunSFAAnalysisResult, per_sweep: bool
) -> tuple[RunSFAAnalysisResult, list[str]]:
    """Trim the instantaneous-frequency lists of an adaptation analysis.

    Args:
        result: The library's analysis.
        per_sweep: Whether to keep the frequency lists, cut to the cap.

    Returns:
        The trimmed analysis and the notes that say what was left out.
    """
    curve = result.curve
    if curve is None:
        return result, []
    if not per_sweep:
        note = (
            "The instantaneous frequencies are left out; set per_sweep to true "
            f"for the first {_CAP} intervals."
        )
        empty = dataclasses.replace(
            curve, spike_indices=[], instantaneous_frequencies=[]
        )
        return dataclasses.replace(result, curve=empty), [note] * bool(
            curve.spike_indices
        )
    notes: list[str] = []
    if len(curve.spike_indices) > _CAP:
        notes.append(
            "spike_indices and instantaneous_frequencies are cut to the first "
            f"{_CAP} of {len(curve.spike_indices)} intervals."
        )
    cut = dataclasses.replace(
        curve,
        spike_indices=curve.spike_indices[:_CAP],
        instantaneous_frequencies=curve.instantaneous_frequencies[:_CAP],
    )
    return dataclasses.replace(result, curve=cut), notes


def _bursts_trimmed(
    result: RunBurstAnalysisResult, per_sweep: bool
) -> tuple[RunBurstAnalysisResult, list[str]]:
    """Trim the burst list of a burst analysis.

    Args:
        result: The library's analysis.
        per_sweep: Whether to keep the bursts, cut to the cap.

    Returns:
        The trimmed analysis and the notes that say what was left out.
    """
    analysis = result.analysis
    if not per_sweep:
        note = (
            "The individual bursts are left out; set per_sweep to true for the "
            f"first {_CAP} bursts."
        )
        empty = dataclasses.replace(analysis, bursts=[])
        return dataclasses.replace(result, analysis=empty), [note] * bool(
            analysis.bursts
        )
    notes: list[str] = []
    if len(analysis.bursts) > _CAP:
        notes.append(f"bursts is cut to the first {_CAP} of {len(analysis.bursts)}.")
    cut = dataclasses.replace(analysis, bursts=analysis.bursts[:_CAP])
    return dataclasses.replace(result, analysis=cut), notes


def ap_metrics(
    run_id: str, sweeps: list[int] | None = None, per_sweep: bool = False
) -> AnalysisReport[RunAPAnalysisResult] | ToolError:
    """Measure the action potentials of a current-clamp run.

    Use it on a current-clamp run such as the ``Action Potential``,
    ``Repetitive Firing`` or ``F-I Curve`` protocol presets.  The counts and
    means (threshold, peak, rise time, half-width, AHP depth) cover every
    spike of the chosen sweeps.

    Args:
        run_id: ID of a current-clamp run.
        sweeps: Sweeps to analyze, by index from 0, or ``None`` for all.
        per_sweep: Whether to list the first spikes of each sweep with their
            own measurements; leave it false for the summary alone.

    Returns:
        The pooled spike metrics, or why they could not be measured.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    if sweeps is not None:
        if (
            isinstance(sweeps, (str, bytes))
            or not isinstance(sweeps, Sequence)
            or not sweeps
        ):
            return ToolError(
                "invalid_argument", "sweeps must be a non-empty list of sweep indexes."
            )
        for index in sweeps:
            if index is None:
                return ToolError("invalid_argument", "sweeps must not hold null.")
            error = check_sweep(record, index, "sweeps entry")
            if error is not None:
                return error
    error = check_flag(per_sweep, "per_sweep")
    if error is not None:
        return error
    result = analyze(
        lambda: analyze_run_aps(record.run, sweeps),
        (ACTION_POTENTIAL, REPETITIVE_FIRING, FI_CURVE),
    )
    if isinstance(result, ToolError):
        return result
    trimmed, notes = _ap_metrics_trimmed(result, per_sweep)
    return AnalysisReport(
        record.summary.run_id, trimmed, (*record.summary.notes, *notes)
    )


def sfa(
    run_id: str, sweep: int | None = None, per_sweep: bool = False
) -> AnalysisReport[RunSFAAnalysisResult] | ToolError:
    """Measure spike-frequency adaptation of one sweep of a current-clamp run.

    Use it on a run with sustained firing, such as the ``Repetitive Firing`` or
    ``F-I Curve`` protocol presets.  The adaptation index is
    ``(f_first - f_last) / f_first``: positive when firing slows.

    Args:
        run_id: ID of a current-clamp run.
        sweep: Sweep to analyze, by index from 0, or ``None`` for the sweep
            with the most spikes.
        per_sweep: Whether to list the first instantaneous frequencies; leave
            it false for the adaptation index and counts alone.

    Returns:
        The adaptation of that sweep, or why it could not be measured.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = check_sweep(record, sweep) or check_flag(per_sweep, "per_sweep")
    if error is not None:
        return error
    result = analyze(
        lambda: analyze_run_sfa(record.run, sweep), (REPETITIVE_FIRING, FI_CURVE)
    )
    if isinstance(result, ToolError):
        return result
    trimmed, notes = _sfa_trimmed(result, per_sweep)
    return AnalysisReport(
        record.summary.run_id, trimmed, (*record.summary.notes, *notes)
    )


def burst_metrics(
    run_id: str, sweep: int | None = None, per_sweep: bool = False
) -> AnalysisReport[RunBurstAnalysisResult] | ToolError:
    """Detect and measure bursts of spikes in one sweep of a current-clamp run.

    Use it on a run with bursting or sustained firing, such as the
    ``Repetitive Firing`` or ``Hyperpolarization Steps`` protocol presets
    (rebound bursts).  The counts and means cover every burst.  Regular tonic
    firing, and a train that stops when the stimulus ends, report no bursts;
    that is a result, not an error.

    Args:
        run_id: ID of a current-clamp run.
        sweep: Sweep to analyze, by index from 0, or ``None`` for the sweep
            with the most spikes.
        per_sweep: Whether to list the first bursts with their own
            measurements; leave it false for the summary alone.

    Returns:
        The burst analysis of that sweep, or why it could not be made.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = check_sweep(record, sweep) or check_flag(per_sweep, "per_sweep")
    if error is not None:
        return error
    result = analyze(
        lambda: analyze_run_bursts(record.run, sweep),
        (REPETITIVE_FIRING, HYPERPOLARIZATION_STEPS),
    )
    if isinstance(result, ToolError):
        return result
    trimmed, notes = _bursts_trimmed(result, per_sweep)
    return AnalysisReport(
        record.summary.run_id, trimmed, (*record.summary.notes, *notes)
    )
