"""Tests that the public analysis result records are immutable."""

import dataclasses

import pytest

import neuroclamp.analysis as analysis
from neuroclamp.analysis import SpikeMetrics


def _result_types() -> list[type]:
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


def test_result_types_are_enumerated() -> None:
    """The export scan finds the result records, so the checks are not vacuous."""
    assert len(_result_types()) >= 25


@pytest.mark.parametrize("cls", _result_types(), ids=lambda cls: cls.__name__)
def test_result_type_is_frozen(cls: type) -> None:
    """Every exported result record is a frozen dataclass.

    Args:
        cls: An exported result record class.
    """
    assert cls.__dataclass_params__.frozen  # ty: ignore[missing-attribute]


def test_assigning_a_result_field_raises() -> None:
    """Assigning to a result field raises; ``dataclasses.replace`` gives a copy."""
    spike = SpikeMetrics(
        index=0,
        threshold_voltage=-50.0,
        threshold_time=1.0,
        upstroke_start_time=1.0,
        peak_voltage=30.0,
        peak_time=2.0,
        rise_time=1.0,
        half_width=1.0,
        ahp_depth=-70.0,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        spike.peak_time = 5.0  # ty: ignore[invalid-assignment]
    moved = dataclasses.replace(spike, peak_time=5.0)
    assert moved.peak_time == pytest.approx(5.0)
    assert spike.peak_time == pytest.approx(2.0)
