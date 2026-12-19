"""Access to stored runs for the analysis tools.

The analysis tools look a run up by ID, check that it is the kind of run the
analysis needs, and select sweeps from it.  Every check returns a
:class:`~neuroclamp_agent.results.ToolError` instead of raising, so that an
agent can read what to run instead.
"""

import math
from collections.abc import Callable

import numpy as np

from neuroclamp.constants import CURRENT_CLAMP

from .registry import RunRecord, default_registry
from .results import ToolError

#: Shortest stimulus in ms that the step analyses measure.  Their steady-state
#: windows are the last 10 to 15 % of the step, which must hold samples.
MIN_STEP_MS: float = 1.0

#: Exceptions an analysis function may raise on a trace it cannot measure.
_ANALYSIS_ERRORS = (ValueError, RuntimeError, FloatingPointError, ZeroDivisionError)


def load_run(run_id: object) -> RunRecord | ToolError:
    """Look up a stored run.

    Args:
        run_id: ID from a run summary.

    Returns:
        The run, or an error when the ID is not a string or names no stored
        run.
    """
    if not isinstance(run_id, str):
        return ToolError("invalid_argument", "run_id must be a string.")
    registry = default_registry()
    record = registry.get(run_id)
    if record is None:
        return ToolError(
            "unknown_run",
            f"No stored run has ID {run_id!r}.  Only the most recent runs are "
            "kept; run the protocol again to get a new ID.",
            valid_values=registry.ids(),
        )
    return record


def incompatible(message: str, *protocol_presets: str) -> ToolError:
    """Build the error for a run that an analysis cannot use.

    Args:
        message: What the analysis needs and which tool produces it.
        *protocol_presets: Protocol presets whose runs the analysis accepts.

    Returns:
        The error.
    """
    return ToolError(
        "incompatible_run", message, suggested_protocol_presets=protocol_presets
    )


def require_current_clamp(
    record: RunRecord, analysis: str, *protocol_presets: str
) -> ToolError | None:
    """Check that a run is a current-clamp run.

    Args:
        record: The run.
        analysis: Name of the analysis, used in the message.
        *protocol_presets: Protocol presets the analysis accepts.

    Returns:
        ``None`` for a current-clamp run, otherwise the error.
    """
    if record.summary.spec.clamp_mode == CURRENT_CLAMP:
        return None
    return incompatible(
        f"{analysis} needs a current-clamp run, but run "
        f"{record.summary.run_id!r} is voltage clamp.  Run run_current_clamp.",
        *protocol_presets,
    )


def require_voltage_clamp(
    record: RunRecord, analysis: str, *protocol_presets: str
) -> ToolError | None:
    """Check that a run is a voltage-clamp run.

    Args:
        record: The run.
        analysis: Name of the analysis, used in the message.
        *protocol_presets: Protocol presets the analysis accepts.

    Returns:
        ``None`` for a voltage-clamp run, otherwise the error.
    """
    if record.summary.spec.clamp_mode != CURRENT_CLAMP:
        return None
    return incompatible(
        f"{analysis} needs a voltage-clamp run, but run "
        f"{record.summary.run_id!r} is current clamp.  Run run_voltage_clamp.",
        *protocol_presets,
    )


def require_step_length(
    record: RunRecord, analysis: str, *protocol_presets: str
) -> ToolError | None:
    """Check that a run's stimulus is long enough to measure a steady state.

    Args:
        record: The run.
        analysis: Name of the analysis, used in the message.
        *protocol_presets: Protocol presets the analysis accepts.

    Returns:
        ``None`` when the stimulus lasts at least :data:`MIN_STEP_MS`,
        otherwise the error.
    """
    duration = record.summary.spec.protocol_params["stimulus_duration"]
    if duration >= MIN_STEP_MS:
        return None
    return incompatible(
        f"{analysis} needs a stimulus of at least {MIN_STEP_MS:g} ms, but run "
        f"{record.summary.run_id!r} has {duration:g} ms.  Raise "
        "stimulus_duration, or use a protocol preset.",
        *protocol_presets,
    )


def check_sweep(record: RunRecord, sweep: object) -> int | ToolError:
    """Check a sweep index against a run.

    Args:
        record: The run.
        sweep: Index of a sweep, counted from 0.

    Returns:
        The index, or an error when it is not an integer or not in the run.
    """
    if isinstance(sweep, bool) or not isinstance(sweep, int):
        return ToolError("invalid_argument", "sweep must be an integer.")
    count = record.summary.sweep_count
    if not 0 <= sweep < count:
        return ToolError(
            "out_of_range",
            f"Run {record.summary.run_id!r} has {count} sweep(s), so sweep must "
            f"be from 0 to {count - 1}; got {sweep}.",
        )
    return sweep


def check_flag(name: str, value: object) -> ToolError | None:
    """Check that an option is a boolean.

    Args:
        name: Name of the option, used in the message.
        value: Its value.

    Returns:
        ``None`` when it is a boolean, otherwise the error.
    """
    if isinstance(value, bool):
        return None
    return ToolError("invalid_argument", f"{name} must be true or false.")


def stimulus_window_ms(record: RunRecord) -> tuple[float, float]:
    """Return the start and end of a run's stimulus.

    Args:
        record: The run.

    Returns:
        Start and end of the stimulus in ms from the start of the sweep.
    """
    params = record.summary.spec.protocol_params
    start = params["pre_stimulus_duration"]
    return start, start + params["stimulus_duration"]


def sweep_levels(record: RunRecord) -> list[float | None]:
    """Return the step level of each sweep of a run.

    Args:
        record: The run.

    Returns:
        One level per sweep, in µA/cm² or mV; ``None`` for a waveform that
        has no step level.
    """
    return [sweep.stimulus for sweep in record.summary.sweeps]


def most_spiking_sweep(record: RunRecord) -> int:
    """Return the sweep of a current-clamp run with the most spikes.

    Args:
        record: The run.

    Returns:
        Its index; among sweeps with equal counts, the last one, which in a
        step family has the largest current.
    """
    counts = [sweep.spike_count or 0 for sweep in record.summary.sweeps]
    return max(range(len(counts)), key=lambda index: (counts[index], index))


def finite(value: float | None) -> float | None:
    """Return a value as a float, or ``None`` when it is missing or not finite.

    Args:
        value: A measurement.

    Returns:
        The value, or ``None`` for ``None``, NaN or an infinity, which JSON
        cannot carry.
    """
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def guarded[T](call: Callable[[], T]) -> T | ToolError:
    """Run an analysis, turning an exception into an error record.

    Args:
        call: The analysis, without arguments.

    Returns:
        What it returned, or an ``analysis_failed`` error carrying the
        exception's message.
    """
    try:
        return call()
    except _ANALYSIS_ERRORS as exc:
        return ToolError("analysis_failed", f"The analysis failed: {exc}")


def even_indices(count: int, cap: int) -> np.ndarray:
    """Pick at most ``cap`` evenly spaced indices into a sequence.

    Args:
        count: Length of the sequence.
        cap: Most indices to return, at least 2.

    Returns:
        Ascending indices that include the first and last element.
    """
    if count <= cap:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, cap).round().astype(int))


def minmax_indices(values: np.ndarray, cap: int) -> np.ndarray:
    """Pick at most ``cap`` samples of a trace that keep its peaks and troughs.

    The trace is split into ``cap // 2`` buckets of equal length, and the
    lowest and highest sample of each bucket are kept.  Unlike a fixed stride,
    this keeps an action potential that is narrower than the stride.

    Args:
        values: The trace.
        cap: Most samples to return, at least 2.

    Returns:
        Ascending sample indices.
    """
    count = len(values)
    if count <= cap:
        return np.arange(count)
    edges = np.linspace(0, count, cap // 2 + 1).astype(int)
    picked: list[int] = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop <= start:
            continue
        bucket = values[start:stop]
        low = start + int(np.argmin(bucket))
        high = start + int(np.argmax(bucket))
        picked.extend(sorted({low, high}))
    return np.asarray(picked, dtype=int)
