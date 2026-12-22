"""Shared steps of the analysis tools: find the run, check arguments, analyze.

Each analysis tool looks a stored run up, checks its arguments against the run,
makes one call to a library analysis and wraps the result.  Whether the run
suits the analysis is the library's to say; its ``ValueError`` message is
passed on as an ``incompatible_run`` error.
"""

import math
from collections.abc import Callable
from typing import TypeVar

from ..registry import RunRecord, default_registry
from ..results import ToolError

T = TypeVar("T")


def find_run(run_id: object) -> RunRecord | ToolError:
    """Look a run up in the default registry.

    Args:
        run_id: ID from a run summary.

    Returns:
        The stored run, or an ``unknown_run`` error that lists the stored IDs.
    """
    registry = default_registry()
    record = registry.get(run_id) if isinstance(run_id, str) else None
    if record is None:
        return ToolError(
            "unknown_run",
            f"No run with ID {run_id!r}; it may never have existed or may have "
            "been dropped to make room for newer runs.",
            valid_values=registry.ids(),
        )
    return record


def check_sweep(
    record: RunRecord, sweep: object, name: str = "sweep"
) -> ToolError | None:
    """Check a sweep index argument against the run's sweeps.

    Args:
        record: The run.
        sweep: The argument; ``None`` means the tool's default and is accepted.
        name: Name of the argument, used in the message.

    Returns:
        ``None`` when the index is acceptable, else the error.
    """
    if sweep is None:
        return None
    if isinstance(sweep, bool) or not isinstance(sweep, int):
        return ToolError("invalid_argument", f"{name} must be an integer sweep index.")
    count = record.run.protocol.n_sweeps
    if not 0 <= sweep < count:
        return ToolError(
            "out_of_range",
            f"{name} {sweep} is outside run {record.summary.run_id!r}, which has "
            f"sweeps 0 to {count - 1}.",
        )
    return None


def check_number(value: object, name: str) -> ToolError | None:
    """Check that an optional argument is a finite number.

    Args:
        value: The argument; ``None`` means the tool's default and is accepted.
        name: Name of the argument, used in the message.

    Returns:
        ``None`` when the argument is acceptable, else the error.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ToolError("invalid_argument", f"{name} must be a number.")
    if not math.isfinite(value):
        return ToolError("invalid_argument", f"{name} must be finite.")
    return None


def check_flag(value: object, name: str) -> ToolError | None:
    """Check that an argument is a boolean.

    Args:
        value: The argument.
        name: Name of the argument, used in the message.

    Returns:
        ``None`` when the argument is a boolean, else the error.
    """
    if isinstance(value, bool):
        return None
    return ToolError("invalid_argument", f"{name} must be true or false.")


def analyze(analysis: Callable[[], T], presets: tuple[str, ...]) -> T | ToolError:
    """Run a library analysis, reporting a run that does not fit as an error.

    Args:
        analysis: Call that runs the analysis on the stored run.
        presets: Protocol presets that give a run the analysis accepts.

    Returns:
        The analysis result, or an ``incompatible_run`` error carrying the
        library's message and ``presets``.
    """
    try:
        return analysis()
    except ValueError as exc:
        return ToolError(
            "incompatible_run", str(exc), suggested_protocol_presets=presets
        )
