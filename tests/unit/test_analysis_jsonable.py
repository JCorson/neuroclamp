"""Tests for converting analysis results to JSON-ready values and their units."""

import dataclasses
import enum
import json
import math

import numpy as np
import pytest

from neuroclamp.analysis import (
    APAnalysisResult,
    BurstAnalysisResult,
    ExponentialFit,
    FIAnalysisResult,
    FIPoint,
    GVAnalysisResult,
    ImpedanceProfile,
    SpikeMetrics,
    analyze_aps,
    result_units,
    to_jsonable,
)


def _spike(index: int = 0) -> SpikeMetrics:
    """Return a spike record with plausible values.

    Args:
        index: Spike number, also used to offset its times.

    Returns:
        A :class:`SpikeMetrics` record.
    """
    return SpikeMetrics(
        index=index,
        threshold_voltage=-50.0,
        threshold_time=10.0 * index,
        upstroke_start_time=10.0 * index,
        peak_voltage=30.0,
        peak_time=10.0 * index + 1.0,
        rise_time=1.0,
        half_width=0.8,
        ahp_depth=None,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.float64(1.5), 1.5),
        (np.float32(0.5), 0.5),
        (np.int64(3), 3),
        (np.bool_(True), True),
        (2, 2),
        ("spike", "spike"),
        (None, None),
    ],
)
def test_scalars_become_builtins(value: object, expected: object) -> None:
    """Numpy scalars become the matching builtin type; builtins pass through.

    Args:
        value: The scalar to convert.
        expected: The expected builtin value.
    """
    converted = to_jsonable(value)
    assert converted == expected
    assert type(converted) is type(expected)


@pytest.mark.parametrize(
    "value",
    [math.nan, math.inf, -math.inf, np.float64(np.nan), np.float32(np.inf)],
)
def test_non_finite_floats_become_none(value: float) -> None:
    """NaN and infinite floats, builtin or numpy, become ``None``.

    Args:
        value: A non-finite float.
    """
    assert to_jsonable(value) is None


def test_negative_zero_keeps_its_sign() -> None:
    """Negative zero is finite and converts with its sign."""
    assert math.copysign(1.0, to_jsonable(np.float64(-0.0))) == -1.0


def test_arrays_become_lists() -> None:
    """Numpy arrays of any shape become nested lists, with NaN as ``None``."""
    assert to_jsonable(np.array(2.0)) == 2.0
    assert to_jsonable(np.array([1.0, np.nan])) == [1.0, None]
    assert to_jsonable(np.arange(4).reshape(2, 2)) == [[0, 1], [2, 3]]


def test_sequences_and_mappings_convert_recursively() -> None:
    """Tuples become lists, and the values of string-keyed mappings convert."""
    value = {"rates": (np.float64(1.0), math.nan), "count": np.int64(2)}
    assert to_jsonable(value) == {"rates": [1.0, None], "count": 2}


def test_enum_member_becomes_its_value() -> None:
    """An enum member converts to its value."""

    class Mode(enum.Enum):
        """A two-member enum."""

        CURRENT = "current"
        VOLTAGE = "voltage"

    assert to_jsonable(Mode.VOLTAGE) == "voltage"
    assert to_jsonable({Mode.CURRENT: 1.0}) == {"current": 1.0}


@pytest.mark.parametrize(
    "value",
    [{1: 2.0}, 1 + 2j, {1.0, 2.0}, b"bytes", object(), SpikeMetrics],
    ids=["int-key", "complex", "set", "bytes", "object", "dataclass-class"],
)
def test_values_without_a_json_form_raise(value: object) -> None:
    """Values with no JSON form raise ``TypeError``.

    Args:
        value: A value that cannot be converted.
    """
    with pytest.raises(TypeError):
        to_jsonable(value)


def test_result_keys_are_field_names() -> None:
    """A result's keys are its field names in declaration order."""
    converted = to_jsonable(_spike())
    assert list(converted) == [f.name for f in dataclasses.fields(SpikeMetrics)]
    assert converted["ahp_depth"] is None


def test_units_name_each_numeric_field() -> None:
    """Each numeric field maps to its unit symbol; counts map to ``""``."""
    units = result_units(SpikeMetrics)
    assert units["threshold_voltage"] == "mV"
    assert units["half_width"] == "ms"
    assert units["index"] == ""


def test_units_nest_like_the_result() -> None:
    """A list of records gives its element's units once, even when empty."""
    units = result_units(APAnalysisResult)
    assert units["isis"] == "ms"
    assert units["firing_rate"] == "Hz"
    assert units["spikes"] == result_units(SpikeMetrics)


def test_units_leave_out_flags_and_labels() -> None:
    """Fields that hold a flag or a label have no entry in the units block."""
    assert "threshold_method" not in result_units(BurstAnalysisResult)
    assert "converged" not in result_units(ExponentialFit)


def test_units_keep_case_and_micro_sign() -> None:
    """Millisiemens and milliseconds, and micromolar, keep distinct symbols."""
    gv = result_units(GVAnalysisResult)
    assert "mS/cm²" in _symbols(gv)
    assert result_units(ExponentialFit)["tau"] == "ms"
    profile = result_units(ImpedanceProfile)
    assert profile["magnitude"] == "kΩ·cm²"
    assert profile["magnitude_mohm"] == "MΩ"
    assert profile["phase"] == "deg"


def _symbols(units: dict[str, object]) -> set[str]:
    """Return every unit symbol in a units block, at any depth.

    Args:
        units: A units block from :func:`result_units`.

    Returns:
        The set of symbols it contains.
    """
    found: set[str] = set()
    for unit in units.values():
        if isinstance(unit, dict):
            found |= _symbols(unit)
        else:
            assert isinstance(unit, str)
            found.add(unit)
    return found


@pytest.mark.parametrize("value", [_spike(), int, "SpikeMetrics"])
def test_units_of_a_non_record_type_raise(value: object) -> None:
    """Only a record class has a units block; an instance or other type raises.

    Args:
        value: Something that is not a dataclass type.
    """
    with pytest.raises(TypeError):
        result_units(value)  # ty: ignore[invalid-argument-type]


def test_properties_are_left_out() -> None:
    """Derived properties of a result are not fields, so they are left out."""
    result = FIAnalysisResult(points=[FIPoint(10.0, 2, 0, 20.0, 25.0, 15.0, True)])
    converted = to_jsonable(result)
    assert list(converted) == ["points"]


def test_failed_fit_residual_becomes_none() -> None:
    """A failed fit's infinite residual converts to ``None``."""
    fit = ExponentialFit(
        amplitude=0.0, tau=0.0, offset=0.0, converged=False, rss=math.inf
    )
    assert to_jsonable(fit)["rss"] is None
    assert result_units(ExponentialFit)["rss"] == "(µA/cm²)²"


def test_measured_ap_result_converts_to_strict_json() -> None:
    """A result measured from a trace converts to JSON with NaN disallowed."""
    time = np.arange(0.0, 100.0, 0.025)
    voltage = np.full_like(time, -65.0)
    for onset in (20.0, 50.0, 80.0):
        voltage += 100.0 * np.exp(-(((time - onset) / 0.5) ** 2))
    result = analyze_aps(time, voltage)
    assert result.spike_count == 3
    text = json.dumps(to_jsonable(result), allow_nan=False)
    assert json.loads(text)["spike_count"] == 3
