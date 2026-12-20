"""Checks shared by the analyses that take a :class:`~neuroclamp.ClampRun`.

Each check raises with a message that names what the run lacks, so a caller can
show it as it is.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable
from typing import TYPE_CHECKING, SupportsIndex, cast

from neuroclamp.constants import CURRENT_CLAMP
from neuroclamp.protocols.clamp_protocol import (
    ClampProtocol,
    CurrentStepProtocol,
    InactivationProtocol,
    VoltageStepProtocol,
)

if TYPE_CHECKING:
    from neuroclamp.runs import ClampRun

# Shortest stimulus, in ms, that a voltage-clamp analysis measures. The
# steady-state current is the mean over the last 10% of the stimulus window, and
# the kinetic fits need samples after the peak; at the simulator's 40 kHz a 1 ms
# stimulus gives 40 samples, 4 of them in the steady-state window.
MIN_STEP_MS = 1.0


def _require_current_clamp(run: ClampRun, analysis: str) -> None:
    """Check that a run is a current-clamp run.

    Args:
        run: The run to check.
        analysis: Name of the analysis, for the error message.

    Raises:
        ValueError: If the run's protocol is not a current-clamp protocol.
    """
    if run.protocol.clamp_mode != CURRENT_CLAMP:
        raise ValueError(
            f"{analysis} needs a current-clamp run, not a "
            f"{run.protocol.clamp_mode} run."
        )


def _check_sweep(run: ClampRun, sweep: SupportsIndex) -> int:
    """Check one sweep index against a run.

    Args:
        run: The run whose sweeps are indexed.
        sweep: Zero-based sweep index.

    Returns:
        The index as a plain ``int``.

    Raises:
        TypeError: If ``sweep`` is a ``bool`` or not an integer.
        ValueError: If ``sweep`` is outside the run's sweeps.
    """
    if isinstance(sweep, bool):
        raise TypeError(f"A sweep index must be an integer, not {sweep!r}.")
    try:
        index = operator.index(sweep)
    except TypeError:
        raise TypeError(
            f"A sweep index must be an integer, not {type(sweep).__name__}."
        ) from None
    n_sweeps = run.protocol.n_sweeps
    if not 0 <= index < n_sweeps:
        raise ValueError(
            f"Sweep index {index} is outside the run's {n_sweeps} sweep(s); "
            f"use 0 to {n_sweeps - 1}."
        )
    return index


def _check_sweeps(run: ClampRun, sweeps: Iterable[SupportsIndex] | None) -> list[int]:
    """Check a selection of sweep indices against a run.

    Args:
        run: The run whose sweeps are indexed.
        sweeps: Zero-based sweep indices in the order wanted, or ``None`` for
            every sweep in order.

    Returns:
        The indices as plain ``int`` values, in the order given.

    Raises:
        TypeError: If ``sweeps`` is a single index rather than a collection of
            indices, or an index is a ``bool`` or not an integer.
        ValueError: If the selection is empty, repeats a sweep or has an index
            outside the run's sweeps.
    """
    n_sweeps = run.protocol.n_sweeps
    if sweeps is None:
        return list(range(n_sweeps))
    if not isinstance(sweeps, Iterable):
        raise TypeError(
            f"sweeps must be a collection of sweep indices, not one index; "
            f"for a single sweep pass [{operator.index(sweeps)}]."
        )
    indices = [_check_sweep(run, sweep) for sweep in sweeps]
    if not indices:
        raise ValueError(f"sweeps is empty; the run has {n_sweeps} sweep(s).")
    if len(set(indices)) != len(indices):
        raise ValueError(f"sweeps repeats a sweep index: {indices}.")
    return indices


def _require_protocol(
    run: ClampRun, protocol_type: type[ClampProtocol], analysis: str
) -> None:
    """Check that the run's protocol is of the type the analysis reads.

    Args:
        run: The run to check.
        protocol_type: The protocol record class the analysis needs.
        analysis: The analysis, as the subject of the message (for example
            ``"An I-V curve"``).

    Raises:
        ValueError: If ``run.protocol`` is not a *protocol_type*.
    """
    protocol = run.protocol
    if not isinstance(protocol, protocol_type):
        raise ValueError(
            f"{analysis} needs a {protocol_type.clamp_mode} "
            f"{protocol_type.protocol_type} run, not a {protocol.clamp_mode} "
            f"{protocol.protocol_type} run."
        )


def _require_sweeps(run: ClampRun, minimum: int, analysis: str) -> None:
    """Check that the run has enough sweeps for the analysis.

    Args:
        run: The run to check.
        minimum: The fewest sweeps the analysis needs.
        analysis: The analysis, as the subject of the message.

    Raises:
        ValueError: If the run has fewer than *minimum* sweeps.
    """
    n_sweeps = run.protocol.n_sweeps
    if n_sweeps < minimum:
        raise ValueError(
            f"{analysis} needs at least {minimum} sweeps, but the run has {n_sweeps}."
        )


def _require_step_length(run: ClampRun, analysis: str) -> None:
    """Check that the run's stimulus is long enough to reach a steady state.

    Args:
        run: The run to check.
        analysis: The analysis, as the subject of the message.

    Raises:
        ValueError: If the stimulus is shorter than :data:`MIN_STEP_MS`.
    """
    duration = run.protocol.stimulus_duration
    if duration < MIN_STEP_MS:
        raise ValueError(
            f"{analysis} needs a stimulus of at least {MIN_STEP_MS:g} ms to "
            f"reach a steady state, but the run's lasts {duration:g} ms."
        )


def _require_step_run(run: ClampRun, analysis: str) -> None:
    """Check that a run suits an analysis of a voltage-step family.

    Args:
        run: The run to check.
        analysis: The analysis, as the subject of the message (for example
            ``"An I-V curve"``).

    Raises:
        ValueError: If the run is not a voltage-clamp Step run, has fewer than
            two sweeps, or has a stimulus shorter than :data:`MIN_STEP_MS`.
    """
    if isinstance(run.protocol, InactivationProtocol):
        raise ValueError(
            f"{analysis} needs a Voltage Clamp Step run, not an Inactivation "
            "run, whose swept voltage is the conditioning prepulse. Use "
            "analyze_inactivation."
        )
    _require_protocol(run, VoltageStepProtocol, analysis)
    _require_sweeps(run, 2, analysis)
    _require_step_length(run, analysis)


def _step_levels(run: ClampRun) -> tuple[float, ...]:
    """Return the level of each sweep of a stepped protocol.

    Call it only after :func:`_require_protocol` has checked for a stepped
    protocol, whose sweeps all have a level.

    Args:
        run: A run of a stepped protocol.

    Returns:
        The level of each sweep, in sweep order.
    """
    return cast("tuple[float, ...]", run.protocol.step_levels)


def _require_step_family(run: ClampRun, analysis: str) -> tuple[float, ...]:
    """Check that a run is a family of current steps and return its levels.

    Args:
        run: The run to check.
        analysis: The analysis, as the subject of the message (for example
            ``"An F-I curve"``).

    Returns:
        The step amplitude of each sweep (µA/cm²), in sweep order.

    Raises:
        ValueError: If the run is not a current-clamp Step run, has fewer than
            two sweeps, or its step has no duration.
    """
    _require_protocol(run, CurrentStepProtocol, analysis)
    _require_sweeps(run, 2, analysis)
    start, end = run.protocol.stimulus_window_ms
    if end <= start:
        raise ValueError(f"{analysis} needs a step, but the step has no duration.")
    return _step_levels(run)
