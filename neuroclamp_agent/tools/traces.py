"""A tool that returns a thinned view of a stored sweep's traces.

The analysis tools return measurements; this tool is for questions where the
shape of a trace matters, such as when a rebound burst starts or how a current
decays.  It returns at most a few hundred samples, never the full trace.
"""

import math

import numpy as np

from neuroclamp.analysis import units as u
from neuroclamp.constants import CURRENT_CLAMP

from .._limits import DEFAULT_TRACE_POINTS, MAX_TRACE_POINTS
from .._parameter_units import stimulus_unit
from ..registry import RunRecord
from ..results import ToolError, TraceSignal, TraceSummary
from ._analysis import check_sweep, find_run

#: Most signals one summary returns.
_MAX_SIGNALS: int = 4

#: Decimal places of a returned time in ms; finer than the 0.025 ms sample
#: interval at any time within the longest sweep.
_TIME_DECIMALS: int = 3

#: Slack in ms when matching a window bound to a sample time, which carries
#: floating-point error; far below any sample interval.
_TIME_TOLERANCE_MS: float = 1e-6


def _signal_units(record: RunRecord) -> dict[str, str]:
    """Return the unit of every signal a sweep of a run has.

    Args:
        record: The run.

    Returns:
        Units keyed by signal name, in the order of the stored fields, with
        ``"stimulus"`` last; ``""`` marks a dimensionless gate.
    """
    neuron = record.run.neuron
    currents = {ch.current_name for ch in neuron.channels} | {"Itotal"}
    gates = {gate.name for gate in neuron.all_gating_variables}
    units: dict[str, str] = {}
    for name in record.run.results.dtype.names or ():
        if name == "time":
            continue
        if name == "voltage":
            units[name] = u.MV["unit"]
        elif name in currents:
            units[name] = u.UA_PER_CM2["unit"]
        elif name == "ca_i":
            units[name] = u.MM["unit"]
        elif name in gates:
            units[name] = u.UNITLESS["unit"]
    units["stimulus"] = stimulus_unit(record.summary.spec.clamp_mode)
    return units


def _round(value: float) -> float:
    """Round a signal value to five significant digits.

    Significant digits rather than the fixed decimal places of ``round``,
    because the signals span many orders of magnitude: a gate or the calcium
    concentration near rest can be 1e-5, which any fixed number of decimals
    short enough for a voltage would round to zero.

    Args:
        value: The value.

    Returns:
        The rounded value.
    """
    return float(f"{value:.5g}")


def _minmax_indices(values: np.ndarray, cap: int) -> np.ndarray:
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


def _check_signals(
    signals: object, units: dict[str, str], record: RunRecord
) -> list[str] | ToolError:
    """Check the requested signal names against those a sweep has.

    Args:
        signals: The requested names, or ``None`` for the default.
        units: Units of the signals the sweep has.
        record: The run.

    Returns:
        The names to return, or the error.
    """
    if signals is None:
        if record.summary.spec.clamp_mode == CURRENT_CLAMP:
            return ["voltage", "stimulus"]
        return ["Itotal", "stimulus"]
    if (
        not isinstance(signals, list)
        or not all(isinstance(name, str) for name in signals)
        or not 1 <= len(signals) <= _MAX_SIGNALS
    ):
        return ToolError(
            "invalid_argument",
            f"signals must be a list of 1 to {_MAX_SIGNALS} signal names.",
            valid_values=tuple(units),
        )
    unknown = [name for name in signals if name not in units]
    if unknown:
        return ToolError(
            "invalid_argument",
            f"Run {record.summary.run_id!r} has no signal named "
            f"{', '.join(map(repr, unknown))}.",
            valid_values=tuple(units),
        )
    return list(dict.fromkeys(signals))


def _bound(name: str, value: object) -> float | None | ToolError:
    """Check one end of a time window.

    Args:
        name: Name of the argument, used in the message.
        value: Time in ms, or ``None`` when not given.

    Returns:
        The time, ``None``, or the error.
    """
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return ToolError("invalid_argument", f"{name} must be a finite number.")
    return float(value)


def _check_window(
    time: np.ndarray, start_ms: object, end_ms: object
) -> tuple[int, int] | ToolError:
    """Find the samples of a time window, clipped to the sweep.

    Args:
        time: Time of each sample in ms.
        start_ms: Start of the window, or ``None`` for the sweep's start.
        end_ms: End of the window, or ``None`` for the sweep's end.

    Returns:
        The first sample and one past the last, or the error.
    """
    start = _bound("start_ms", start_ms)
    if isinstance(start, ToolError):
        return start
    end = _bound("end_ms", end_ms)
    if isinstance(end, ToolError):
        return end
    first, last = float(time[0]), float(time[-1])
    start = first if start is None else max(first, start)
    end = last if end is None else min(last, end)
    if start >= end:
        return ToolError(
            "out_of_range",
            "The window must end after it starts and overlap the sweep, which "
            f"runs from {first:g} to {last:g} ms.",
        )
    lo = int(np.searchsorted(time, start - _TIME_TOLERANCE_MS, side="left"))
    hi = int(np.searchsorted(time, end + _TIME_TOLERANCE_MS, side="right"))
    if hi <= lo:
        return ToolError(
            "out_of_range",
            f"The window from {start:g} to {end:g} ms holds no sample; samples "
            f"are {float(time[1] - time[0]):g} ms apart.",
        )
    return lo, hi


def trace_summary(
    run_id: str,
    sweep: int = 0,
    start_ms: float | None = None,
    end_ms: float | None = None,
    signals: list[str] | None = None,
    max_points: int = DEFAULT_TRACE_POINTS,
) -> TraceSummary | ToolError:
    """Return a thinned view of one sweep's traces over a time window.

    Use it when the shape of a trace matters and no analysis tool measures
    it.  A long window is thinned by keeping the lowest and highest sample of
    the first signal in each of equal time buckets, so spikes are not lost;
    narrow the window for detail.  The minimum and maximum of each signal over
    every sample of the window are also given, to five significant digits.

    Args:
        run_id: ID of any run.
        sweep: Sweep to show, from 0.
        start_ms: Start of the window in ms; the sweep's start when left out.
        end_ms: End of the window in ms, inclusive; the sweep's end when left
            out.
        signals: Up to four signals: ``"voltage"``, ``"stimulus"`` (the
            injected current or the command voltage), ``"Itotal"``, a
            channel's current such as ``"INa"``, a gate such as ``"m"``, or
            ``"ca_i"``.  Defaults to voltage and stimulus in current clamp,
            and total current and stimulus in voltage clamp.
        max_points: Most samples to return, from 2 to 500.

    Returns:
        The kept times and each signal's values with its unit; or an error,
        such as ``invalid_argument`` listing the run's signal names.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = check_sweep(record, sweep)
    if error is not None:
        return error
    if sweep is None:
        return ToolError("invalid_argument", "sweep must be an integer sweep index.")
    if isinstance(max_points, bool) or not isinstance(max_points, int):
        return ToolError("invalid_argument", "max_points must be an integer.")
    if not 2 <= max_points <= MAX_TRACE_POINTS:
        return ToolError(
            "out_of_range", f"max_points must be from 2 to {MAX_TRACE_POINTS}."
        )
    units = _signal_units(record)
    names = _check_signals(signals, units, record)
    if isinstance(names, ToolError):
        return names
    result = record.run.results[sweep]
    time = result["time"]
    window = _check_window(time, start_ms, end_ms)
    if isinstance(window, ToolError):
        return window
    lo, hi = window

    columns = {
        name: record.run.protocol.stimulus[sweep]
        if name == "stimulus"
        else result[name]
        for name in names
    }
    windowed = {name: values[lo:hi] for name, values in columns.items()}
    picked = _minmax_indices(windowed[names[0]], max_points)
    return TraceSummary(
        run_id=record.summary.run_id,
        sweep_index=sweep,
        start=float(time[lo]),
        end=float(time[hi - 1]),
        source_sample_count=hi - lo,
        source_sample_interval=float(time[1] - time[0]),
        method="all samples" if len(picked) == hi - lo else "min-max per bucket",
        time=tuple(round(float(t), _TIME_DECIMALS) for t in time[lo:hi][picked]),
        signals=tuple(
            TraceSignal(
                name=name,
                unit=units[name],
                values=tuple(_round(float(v)) for v in values[picked]),
                window_min=_round(float(values.min())),
                window_max=_round(float(values.max())),
            )
            for name, values in windowed.items()
        ),
    )
