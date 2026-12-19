"""Units of analysis result fields and conversion of results to JSON-ready values.

Every numeric field of a result record in :mod:`neuroclamp.analysis` declares
its unit as dataclass field metadata under the key ``"unit"``. A field such
as ``SpikeMetrics.peak_voltage`` is declared as
``dataclasses.field(metadata=MV)``, and its unit is read back with
``dataclasses.fields(SpikeMetrics)``. An empty unit (``""``) marks a count or
a dimensionless ratio. Fields that are not numbers (flags, labels and nested
records) declare no unit.

:func:`to_jsonable` converts a result to builtin values that ``json.dumps``
accepts, optionally appending each field's unit to its key.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import types
from collections.abc import Mapping
from typing import Any

import numpy as np

#: Key suffix for each unit symbol used by the analysis results. The suffix
#: spells the unit in lower-case ASCII so it can be part of an identifier.
_KEY_SUFFIXES: dict[str, str] = {
    "mV": "mv",
    "ms": "ms",
    "Hz": "hz",
    "µA/cm²": "ua_per_cm2",
    "(µA/cm²)²": "ua_per_cm2_sq",
    "mS/cm²": "ms_per_cm2",
    "kΩ·cm²": "kohm_cm2",
    "MΩ": "mohm",
    "µF/cm²": "uf_per_cm2",
    "pF": "pf",
    "cm²": "cm2",
    "µM": "um",
    "deg": "deg",
}


def _unit(symbol: str) -> Mapping[str, str]:
    """Return read-only field metadata that declares a unit.

    Args:
        symbol: The unit symbol, a key of ``_KEY_SUFFIXES``, or ``""`` for a
            count or a dimensionless ratio.

    Returns:
        A read-only mapping ``{"unit": symbol}`` to pass as
        ``dataclasses.field(metadata=...)``.

    Raises:
        ValueError: If ``symbol`` has no key suffix.
    """
    if symbol and symbol not in _KEY_SUFFIXES:
        raise ValueError(f"unit {symbol!r} has no key suffix in _KEY_SUFFIXES")
    return types.MappingProxyType({"unit": symbol})


#: Millivolts.
MV = _unit("mV")
#: Milliseconds.
MS = _unit("ms")
#: Hertz.
HZ = _unit("Hz")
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
#: Degrees of phase.
DEG = _unit("deg")
#: A count or a dimensionless ratio.
UNITLESS = _unit("")


def _key(field: dataclasses.Field[Any], unit_suffixes: bool) -> str:
    """Return the JSON key for a result field.

    Args:
        field: The dataclass field.
        unit_suffixes: Whether to append the field's unit to its name.

    Returns:
        The field name, followed by ``_<suffix>`` when ``unit_suffixes`` is
        set and the field has a unit. A name that already ends in its unit's
        suffix, such as ``tau_ms``, is returned unchanged.
    """
    unit = field.metadata.get("unit", "")
    if not unit_suffixes or not unit:
        return field.name
    suffix = _KEY_SUFFIXES[unit]
    if field.name.endswith(f"_{suffix}"):
        return field.name
    return f"{field.name}_{suffix}"


def to_jsonable(value: object, *, unit_suffixes: bool = False) -> Any:
    """Convert an analysis result to builtin values that convert to JSON.

    The conversion is recursive:

    - a dataclass instance becomes a dict of its fields, in declaration
      order (properties are left out);
    - a mapping with string keys becomes a dict (an enum key becomes its
      value);
    - a list, tuple or numpy array becomes a list;
    - numpy scalars become ``bool``, ``int`` or ``float``;
    - NaN and infinite floats become ``None``;
    - an enum member becomes its converted value;
    - ``None``, ``bool``, ``int``, ``float`` and ``str`` pass through.

    The result of ``to_jsonable`` therefore converts with
    ``json.dumps(..., allow_nan=False)``.

    Each numeric field of a result record declares its unit as field metadata
    under the key ``"unit"`` (``""`` for a count or a dimensionless ratio).
    With ``unit_suffixes`` set, the unit is appended to the field's key in
    lower-case ASCII, at every nesting level: ``mean_peak_voltage`` becomes
    ``mean_peak_voltage_mv``. The suffixes are ``mv`` (mV), ``ms`` (ms),
    ``hz`` (Hz), ``ua_per_cm2`` (µA/cm²), ``ua_per_cm2_sq`` ((µA/cm²)²),
    ``ms_per_cm2`` (mS/cm²), ``kohm_cm2`` (kΩ·cm²), ``mohm`` (MΩ),
    ``uf_per_cm2`` (µF/cm²), ``pf`` (pF), ``cm2`` (cm²), ``um`` (µM) and
    ``deg`` (degrees). A field whose name already ends in its suffix, such as
    ``tau_ms``, keeps its name, and mapping keys are never changed.

    Args:
        value: An analysis result, or any value built from the types above.
        unit_suffixes: Whether to append each field's unit to its key.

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
        ...     mean_firing_rate=25.0,
        ...     initial_firing_rate=40.0,
        ...     steady_state_firing_rate=float("nan"),
        ... )
        >>> to_jsonable(point, unit_suffixes=True)["current_step_ua_per_cm2"]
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
        return to_jsonable(value.value, unit_suffixes=unit_suffixes)
    if isinstance(value, str):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            _key(field, unit_suffixes): to_jsonable(
                getattr(value, field.name), unit_suffixes=unit_suffixes
            )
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
            converted[str(key)] = to_jsonable(item, unit_suffixes=unit_suffixes)
        return converted
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item, unit_suffixes=unit_suffixes) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist(), unit_suffixes=unit_suffixes)
    raise TypeError(f"{type(value).__name__} has no JSON form")
