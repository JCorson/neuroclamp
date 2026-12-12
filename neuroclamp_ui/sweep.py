"""Sweep data model for simulation result transfer and overlay display."""

from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, PlainSerializer, PlainValidator

from neuroclamp.analysis.derivatives import compute_dvdt

# Top-level columns that are not stored in either per-channel dict: time,
# voltage, and the summed total current.  Every other column is sorted into
# ``channel_currents`` (currents) or ``channel_gating`` (gating variables).
_RESERVED_COLUMNS = frozenset({"time", "voltage", "Itotal"})


def _as_trace(value: object) -> npt.NDArray[np.float64]:
    """Validate a trace into a detached, read-only 1-D float64 array.

    The value is always copied, so the sweep never aliases the caller's
    array or a strided field view of a structured simulation result.

    Args:
        value: Any 1-D array-like of numbers (array, list, or tuple).

    Returns:
        A read-only float64 copy of ``value``.

    Raises:
        ValueError: If ``value`` is not one-dimensional.
    """
    arr = np.array(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"trace must be 1-D, got {arr.ndim}-D")
    arr.setflags(write=False)
    return arr


def _trace_to_list(arr: npt.NDArray[np.float64]) -> list[float]:
    """Serialize a trace array to a list of Python floats.

    Args:
        arr: The trace array.

    Returns:
        The samples as a list.
    """
    return arr.tolist()


#: A sweep trace: stored as a read-only float64 array, accepted from any 1-D
#: array-like, and dumped (``model_dump`` / JSON) as a list of floats.
TraceArray = Annotated[
    npt.NDArray[np.float64],
    PlainValidator(_as_trace),
    PlainSerializer(_trace_to_list, return_type=list[float]),
]

_TRACE_FIELDS = ("time", "voltage", "dvdt", "total_current", "stimulus")


def _traces_equal(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> bool:
    """Return whether two traces hold the same samples, treating NaN as equal.

    Args:
        a: First trace.
        b: Second trace.

    Returns:
        True when the traces have the same shape and values.
    """
    return bool(np.array_equal(a, b, equal_nan=True))


def _trace_dicts_equal(
    a: dict[str, npt.NDArray[np.float64]], b: dict[str, npt.NDArray[np.float64]]
) -> bool:
    """Return whether two trace dicts have the same keys and equal traces.

    Args:
        a: First mapping of name to trace.
        b: Second mapping of name to trace.

    Returns:
        True when both dicts have the same keys and every trace matches.
    """
    return a.keys() == b.keys() and all(_traces_equal(a[k], b[k]) for k in a)


class StoredTraceChip(BaseModel):
    """The label and color of a stored reference trace, for its UI chip.

    Attributes:
        label: Display name of the stored trace.
        color: Hex color string of the stored trace.
    """

    label: str
    color: str


class Sweep(BaseModel):
    """A simulation result snapshot used for overlay display.

    Every trace is a 1-D float64 NumPy array marked read-only, so traces can
    be shared between sweeps without copying.  The constructor accepts any
    1-D array-like (lists included) and copies it; ``model_dump`` and JSON
    dumps give lists of floats.  Unpickling marks the traces read-only again,
    since pickle protocols below 5 (Reflex's state pickling among them) drop
    the flag.  ``model_copy(update=...)`` skips validation, so traces passed
    to it must already be read-only float64 arrays (see ``as_reference``).
    ``voltage`` and ``dvdt`` are empty for a result without a ``voltage``
    column (test ``.size``, never truthiness); a voltage-clamp sweep holds the
    command voltage there.  ``channel_gating`` also holds ``ca_i`` (mM) when
    the neuron has Ca²⁺ dynamics.

    Attributes:
        label: Display name shown in the plot legend.
        color: Hex color string; empty string means Plotly chooses the color.
        time: Time axis values in ms.
        voltage: Membrane voltage in mV.
        dvdt: Time derivative of membrane voltage in mV/ms.
        total_current: Sum of ion currents in µA/cm².
        stimulus: Stimulus waveform (current µA/cm² or voltage command mV).
        clamp_mode: CURRENT_CLAMP or VOLTAGE_CLAMP.
        channel_currents: Per-channel currents keyed by simulation column
            name (``"INa"``, ``"IK"``, ``"INaL"``, ``"IKL"``, ``"Ih"``,
            ``"IKv31"``, …).  Channels absent from a preset are omitted.
        channel_gating: Per-channel gating variable traces keyed by variable
            name (``"n"``, ``"m"``, ``"h"``, ``"sNa12"``, ``"r"``, ``"a"``,
            …).  Gates absent from a preset are omitted.
    """

    label: str
    color: str
    time: TraceArray
    voltage: TraceArray
    dvdt: TraceArray
    total_current: TraceArray
    stimulus: TraceArray
    clamp_mode: str
    channel_currents: dict[str, TraceArray] = {}
    channel_gating: dict[str, TraceArray] = {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled sweep and mark its traces read-only again.

        Args:
            state: The pickled state, as produced by ``__getstate__``.
        """
        super().__setstate__(state)
        for arr in self._all_traces():
            arr.setflags(write=False)

    def _all_traces(self) -> list[npt.NDArray[np.float64]]:
        """Return every trace of the sweep, channel traces included.

        Returns:
            The top-level traces followed by the channel current and gating
            traces.
        """
        return [
            *(getattr(self, f) for f in _TRACE_FIELDS),
            *self.channel_currents.values(),
            *self.channel_gating.values(),
        ]

    def __eq__(self, other: object) -> bool:
        """Compare sweeps field by field, comparing traces by value.

        Pydantic's default equality compares field values with ``==``, which
        is ambiguous for arrays, so traces are compared with
        ``np.array_equal`` (NaN equal to NaN).

        Args:
            other: The object to compare with.

        Returns:
            True when every field matches; ``NotImplemented`` for non-sweeps.
        """
        if not isinstance(other, Sweep):
            return NotImplemented
        return (
            (self.label, self.color, self.clamp_mode)
            == (other.label, other.color, other.clamp_mode)
            and all(
                _traces_equal(getattr(self, f), getattr(other, f))
                for f in _TRACE_FIELDS
            )
            and _trace_dicts_equal(self.channel_currents, other.channel_currents)
            and _trace_dicts_equal(self.channel_gating, other.channel_gating)
        )

    def as_reference(self, label: str, color: str) -> "Sweep":
        """Return a stored-reference copy of this sweep under a new label.

        A stored trace is only ever plotted as voltage or total current
        against its stimulus, so the copy drops dV/dt and the per-channel
        traces.  The remaining arrays are read-only and shared, not copied.

        Args:
            label: Display name of the stored trace.
            color: Hex color string of the stored trace.

        Returns:
            A new Sweep with the given label and color.
        """
        return self.model_copy(
            update={
                "label": label,
                "color": color,
                "dvdt": _as_trace(()),
                "channel_currents": {},
                "channel_gating": {},
            }
        )

    @classmethod
    def from_result(
        cls,
        result,
        stimulus,
        label: str,
        color: str,
        mode: str,
    ) -> "Sweep":
        """Create a Sweep from a simulation result structured array.

        Per-channel current columns (anything starting with ``"I"`` other
        than ``"Itotal"``) become entries in ``channel_currents``; remaining
        non-reserved columns become ``channel_gating``.

        Args:
            result: Simulation result structured array with a ``"time"`` field.
            stimulus: Stimulus array (current or voltage command).
            label: Display name for this sweep in the legend.
            color: Hex color string; pass empty string to use Plotly default.
            mode: Clamp mode — CURRENT_CLAMP or VOLTAGE_CLAMP.

        Returns:
            A fully populated Sweep instance.
        """
        columns = list(result.dtype.names)
        empty = np.empty(0)

        channel_currents: dict[str, npt.NDArray[np.float64]] = {}
        channel_gating: dict[str, npt.NDArray[np.float64]] = {}
        for col in columns:
            if col in _RESERVED_COLUMNS:
                continue
            if col.startswith("I"):
                channel_currents[col] = result[col]
            else:
                channel_gating[col] = result[col]

        time_arr = result["time"]
        if "voltage" in columns:
            voltage = result["voltage"]
            dvdt = compute_dvdt(time_arr, voltage)
        else:
            voltage = dvdt = empty

        return cls(
            label=label,
            color=color,
            clamp_mode=mode,
            time=time_arr,
            stimulus=stimulus,
            voltage=voltage,
            dvdt=dvdt,
            total_current=result["Itotal"] if "Itotal" in columns else empty,
            channel_currents=channel_currents,
            channel_gating=channel_gating,
        )
