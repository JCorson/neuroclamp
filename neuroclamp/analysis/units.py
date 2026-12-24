"""Units of analysis result fields and conversion of results to JSON-ready values.

Every numeric field of a result record in :mod:`neuroclamp.analysis` declares
its unit as dataclass field metadata under the key ``"unit"``. A field such
as ``SpikeMetrics.peak_voltage`` is declared as
``dataclasses.field(metadata=MV)``, and its unit is read back with
``dataclasses.fields(SpikeMetrics)``. An empty unit (``""``) marks a count or
a dimensionless ratio. Fields that are not numbers (flags, labels and nested
records) declare no unit. The unit constants, such as ``MV`` and ``MS``, can
declare the units of any other dataclass in the same way.

:func:`to_jsonable` converts a result to builtin values that ``json.dumps``
accepts, and :func:`result_units` gives the units of a result type's fields
with the same nesting, so the two can be sent side by side. Units travel in
their own block rather than in the keys, so a symbol keeps its case and its
µ: ``ms`` (milliseconds) and ``mS/cm²`` (millisiemens) stay distinct.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import types
import typing
from collections.abc import Mapping
from typing import Any

import numpy as np

#: Every unit symbol that the analysis results and the records of
#: ``neuroclamp_agent`` declare, besides ``""``.
_UNIT_SYMBOLS: frozenset[str] = frozenset(
    {
        "mV",
        "ms",
        "Hz",
        "Hz/(µA/cm²)",
        "Hz/nA",
        "µA/cm²",
        "(µA/cm²)²",
        "mS/cm²",
        "kΩ·cm²",
        "MΩ",
        "µF/cm²",
        "pF",
        "cm²",
        "µM",
        "mM",
        "K",
        "mM/(µA/cm²·ms)",
        "deg",
    }
)


def _unit(symbol: str) -> Mapping[str, str]:
    """Return read-only field metadata that declares a unit.

    Args:
        symbol: The unit symbol, one of ``_UNIT_SYMBOLS``, or ``""`` for a
            count or a dimensionless ratio.

    Returns:
        A read-only mapping ``{"unit": symbol}`` to pass as
        ``dataclasses.field(metadata=...)``.

    Raises:
        ValueError: If ``symbol`` is not a known unit symbol.
    """
    if symbol and symbol not in _UNIT_SYMBOLS:
        raise ValueError(f"unit {symbol!r} is not in _UNIT_SYMBOLS")
    return types.MappingProxyType({"unit": symbol})


#: Millivolts.
MV = _unit("mV")
#: Milliseconds.
MS = _unit("ms")
#: Hertz.
HZ = _unit("Hz")
#: Firing-rate gain, hertz per microampere per square centimeter.
HZ_PER_UA_PER_CM2 = _unit("Hz/(µA/cm²)")
#: Absolute firing-rate gain, hertz per nanoampere.
HZ_PER_NA = _unit("Hz/nA")
#: Current density, microamperes per square centimeter.
UA_PER_CM2 = _unit("µA/cm²")
#: Squared current density, for a fit's residual sum of squares.
UA_PER_CM2_SQ = _unit("(µA/cm²)²")
#: Conductance density, millisiemens per square centimeter.
MS_PER_CM2 = _unit("mS/cm²")
#: Specific resistance, kilohm square centimeters.
KOHM_CM2 = _unit("kΩ·cm²")
#: Megohms.
MOHM = _unit("MΩ")
#: Specific capacitance, microfarads per square centimeter.
UF_PER_CM2 = _unit("µF/cm²")
#: Picofarads.
PF = _unit("pF")
#: Square centimeters.
CM2 = _unit("cm²")
#: Micromolar.
UM = _unit("µM")
#: Millimolar.
MM = _unit("mM")
#: Kelvin.
KELVIN = _unit("K")
#: Calcium conversion factor, millimolar per microampere per square centimeter
#: and millisecond.
MM_PER_UA_PER_CM2_MS = _unit("mM/(µA/cm²·ms)")
#: Degrees of phase.
DEG = _unit("deg")
#: A count or a dimensionless ratio.
UNITLESS = _unit("")


def _record_type(hint: Any) -> type | None:
    """Return the result record type a field holds, if it holds records.

    Args:
        hint: A resolved field type hint.

    Returns:
        The dataclass type for a field that holds a record, an optional
        record, or a list or tuple of records; ``None`` for any other field.
    """
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        members = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        return _record_type(members[0]) if len(members) == 1 else None
    if typing.get_origin(hint) in (list, tuple):
        items = [arg for arg in typing.get_args(hint) if arg is not Ellipsis]
        return _record_type(items[0]) if len(items) == 1 else None
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return hint
    return None


def result_units(result_type: type) -> dict[str, Any]:
    """Return the units of a result type's fields, nested like the result.

    The units block has the same keys and nesting as ``to_jsonable`` of a
    result of this type, for the fields that hold numbers or records:

    - a numeric field maps to its unit symbol, such as ``"mV"``, ``"mS/cm²"``
      or ``"µM"``, or to ``""`` for a count or a dimensionless ratio; a list
      of numbers maps to the unit of each element;
    - a field that holds a record, or a list of records, maps to the units
      block of the record type, given once rather than once per element;
    - flags and labels are left out.

    Send the block once beside the values, so that a reader looks up each
    field's unit instead of inferring it from the field's name.

    Args:
        result_type: A result record class from :mod:`neuroclamp.analysis`,
            such as ``APAnalysisResult``. For a result object, pass
            ``type(result)``.

    Returns:
        A dict of unit symbols and nested dicts, ready for ``json.dumps``.

    Raises:
        TypeError: If ``result_type`` is not a dataclass type.

    Example:
        >>> from neuroclamp.analysis import APAnalysisResult, result_units
        >>> units = result_units(APAnalysisResult)
        >>> units["firing_rate"]
        'Hz'
        >>> spike_units = units["spikes"]
        >>> spike_units["peak_voltage"]
        'mV'
    """
    if not (isinstance(result_type, type) and dataclasses.is_dataclass(result_type)):
        raise TypeError(f"{result_type!r} is not a dataclass type")
    hints = typing.get_type_hints(result_type)
    units: dict[str, Any] = {}
    for field in dataclasses.fields(result_type):
        if "unit" in field.metadata:
            units[field.name] = field.metadata["unit"]
            continue
        record = _record_type(hints[field.name])
        if record is not None:
            units[field.name] = result_units(record)
    return units


def to_jsonable(value: object) -> Any:
    """Convert an analysis result to builtin values that convert to JSON.

    The conversion is recursive:

    - a dataclass instance becomes a dict of its fields, keyed by field
      name in declaration order (properties are left out);
    - a mapping with string keys becomes a dict (an enum key becomes its
      value);
    - a list, tuple or numpy array becomes a list;
    - numpy scalars become ``bool``, ``int`` or ``float``;
    - NaN and infinite floats become ``None``;
    - an enum member becomes its converted value;
    - ``None``, ``bool``, ``int``, ``float`` and ``str`` pass through.

    The result of ``to_jsonable`` therefore converts with
    ``json.dumps(..., allow_nan=False)``. The values carry no units; get them
    with ``result_units(type(value))``.

    Args:
        value: An analysis result, or any value built from the types above.

    Returns:
        The value as nested ``dict``, ``list``, ``str``, ``int``, ``float``,
        ``bool`` and ``None``.

    Raises:
        TypeError: If ``value`` contains a type with no JSON form, such as a
            complex number, a set, or a mapping with a non-string key.

    Example:
        >>> from neuroclamp.analysis import FIPoint, to_jsonable
        >>> point = FIPoint(
        ...     current_step=10.0,
        ...     spike_count=3,
        ...     pre_stimulus_spike_count=0,
        ...     mean_firing_rate=25.0,
        ...     initial_firing_rate=40.0,
        ...     steady_state_firing_rate=float("nan"),
        ...     fires_throughout=True,
        ... )
        >>> to_jsonable(point)["current_step"]
        10.0
        >>> to_jsonable(point)["steady_state_firing_rate"] is None
        True
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value)
    if isinstance(value, str):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, enum.Enum):
                key = key.value
            if not isinstance(key, str):
                raise TypeError(
                    f"mapping key {key!r} is a {type(key).__name__}, not a str"
                )
            converted[str(key)] = to_jsonable(item)
        return converted
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    raise TypeError(f"{type(value).__name__} has no JSON form")
