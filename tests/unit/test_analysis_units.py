"""Tests that every analysis result field declares its unit and converts to JSON."""

import dataclasses
import json
import types
import typing
from typing import Any

import numpy as np
import pytest

import neuroclamp.analysis as analysis
from neuroclamp.analysis import to_jsonable
from neuroclamp.analysis._units import _KEY_SUFFIXES, _key, _unit


def _result_types() -> list[Any]:
    """Return every dataclass type exported by ``neuroclamp.analysis``.

    Returns:
        The exported result record classes, in ``__all__`` order.
    """
    exported = (getattr(analysis, name) for name in analysis.__all__)
    return [
        obj
        for obj in exported
        if isinstance(obj, type) and dataclasses.is_dataclass(obj)
    ]


def _strip_none(hint: Any) -> Any:
    """Return a type hint with ``None`` removed from a union.

    Args:
        hint: A resolved type hint.

    Returns:
        The single non-``None`` member of an optional hint, or ``hint``.
    """
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        members = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(members) == 1:
            return members[0]
    return hint


def _is_number(hint: Any) -> bool:
    """Return whether a type hint is a number, excluding ``bool``.

    Args:
        hint: A type hint with ``None`` removed.

    Returns:
        ``True`` for ``int`` and ``float``.
    """
    return hint in (int, float)


def _is_numeric(hint: Any) -> bool:
    """Return whether a field with this hint holds numbers that need a unit.

    Args:
        hint: A resolved field type hint.

    Returns:
        ``True`` for a number or a list of numbers, optional or not; ``False``
        for a flag, a label, a nested record or a list of records.

    Raises:
        AssertionError: If the hint is of a kind the unit checks do not
            classify, such as a tuple or an array, so a new kind of field
            cannot slip past them.
    """
    hint = _strip_none(hint)
    if typing.get_origin(hint) is list:
        (item,) = typing.get_args(hint)
        return _is_numeric(item)
    if _is_number(hint):
        return True
    known = hint in (bool, str) or (
        isinstance(hint, type) and dataclasses.is_dataclass(hint)
    )
    assert known, f"unclassified field type {hint!r}"
    return False


def _example(hint: Any, nonfinite: float) -> Any:
    """Build an example value for a type hint, with numpy scalars for numbers.

    Args:
        hint: A resolved type hint.
        nonfinite: The value to use for every float (NaN or an infinity).

    Returns:
        A value of the hinted type: numpy scalars for numbers and flags, two
        entries for a list, and a recursively built record for a dataclass.
    """
    hint = _strip_none(hint)
    if hint is bool:
        return np.bool_(True)
    if hint is int:
        return np.int64(2)
    if hint is float:
        return np.float64(nonfinite)
    if hint is str:
        return "label"
    if typing.get_origin(hint) is list:
        (item,) = typing.get_args(hint)
        return [_example(item, nonfinite) for _ in range(2)]
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        hints = typing.get_type_hints(hint)
        return hint(
            **{
                field.name: _example(hints[field.name], nonfinite)
                for field in dataclasses.fields(hint)
            }
        )
    raise AssertionError(f"no example value for {hint!r}")


def test_result_types_are_enumerated() -> None:
    """The export scan finds the result records, so the checks are not vacuous."""
    assert len(_result_types()) >= 25


@pytest.mark.parametrize("cls", _result_types(), ids=lambda cls: cls.__name__)
def test_numeric_fields_declare_a_known_unit(cls: Any) -> None:
    """Every numeric field declares a unit with a key suffix, or ``""``.

    Args:
        cls: An exported result record class.
    """
    hints = typing.get_type_hints(cls)
    for field in dataclasses.fields(cls):
        if _is_numeric(hints[field.name]):
            assert "unit" in field.metadata, f"{cls.__name__}.{field.name}"
            unit = field.metadata["unit"]
            assert unit == "" or unit in _KEY_SUFFIXES, f"{cls.__name__}.{field.name}"


@pytest.mark.parametrize("cls", _result_types(), ids=lambda cls: cls.__name__)
def test_non_numeric_fields_declare_no_unit(cls: Any) -> None:
    """Flags, labels and nested records declare no unit.

    Args:
        cls: An exported result record class.
    """
    hints = typing.get_type_hints(cls)
    for field in dataclasses.fields(cls):
        if not _is_numeric(hints[field.name]):
            assert "unit" not in field.metadata, f"{cls.__name__}.{field.name}"


@pytest.mark.parametrize("cls", _result_types(), ids=lambda cls: cls.__name__)
def test_suffixed_keys_are_unique(cls: Any) -> None:
    """Appending units never gives two fields of one record the same key.

    Args:
        cls: An exported result record class.
    """
    keys = [_key(field, unit_suffixes=True) for field in dataclasses.fields(cls)]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("unit_suffixes", [False, True])
@pytest.mark.parametrize("cls", _result_types(), ids=lambda cls: cls.__name__)
def test_every_result_converts_to_strict_json(
    cls: Any, unit_suffixes: bool, nonfinite: float
) -> None:
    """Every result type, filled with numpy and non-finite values, converts to JSON.

    Args:
        cls: An exported result record class.
        unit_suffixes: Whether keys carry their units.
        nonfinite: The value used for every float field.
    """
    result = _example(cls, nonfinite)
    json.dumps(to_jsonable(result, unit_suffixes=unit_suffixes), allow_nan=False)


def test_unknown_unit_symbol_raises() -> None:
    """Declaring a unit with no key suffix fails when the module is imported."""
    with pytest.raises(ValueError, match="no key suffix"):
        _unit("furlong")
