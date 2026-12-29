"""Tests for the target files and how a value is judged (no simulation runs)."""

import copy
from typing import Any

import pytest

from neuroclamp.constants import CORTICAL_PYRAMIDAL, PURKINJE
from neuroclamp_agent import ToolError, check_targets
from neuroclamp_agent._targets import Target, parse_target_set, target_sets
from neuroclamp_agent.results import KnownDeviation
from neuroclamp_agent.tools.targets import _status

_DATA: dict[str, Any] = {
    "preset": CORTICAL_PYRAMIDAL,
    "source": {
        "citation": "Author (2000), Journal 1:1",
        "doi": "10.1000/1",
        "preparation": "cells",
        "temperature": "31 °C",
    },
    "conditions": {
        "step_duration": 500.0,
        "deflection": 7.5,
        "dvdt_threshold": 20.0,
        "temperature": 304.15,
    },
    "target": [
        {"metric": "half_width", "unit": "ms", "mean": 1.0, "sem": 0.1, "n": 16}
    ],
}


def test_range_is_two_standard_deviations_from_a_standard_error() -> None:
    """An SEM of 0.1 over 16 cells is an SD of 0.4, so the range is ±0.8."""
    (target,) = parse_target_set(_DATA).targets

    assert target.sd == pytest.approx(0.4)
    assert (target.low, target.high) == pytest.approx((0.2, 1.8))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"metric": "charm"}, "unknown metric"),
        ({"unit": "s"}, "half_width is in 'ms'"),
        ({"sd": 0.4}, "either sd or sem"),
        ({"n": 1}, "number of cells"),
        ({"sem": 0.0}, "positive spread"),
        ({"known_deviation": {"reason": "r", "limit": 1.1}}, "within the range"),
    ],
)
def test_invalid_target_is_rejected(change: dict[str, Any], message: str) -> None:
    """A mistake in a target entry is an error that names it.

    Args:
        change: Values that replace those of a valid entry.
        message: Part of the expected message.
    """
    data = copy.deepcopy(_DATA)
    data["target"][0] |= change

    with pytest.raises(ValueError, match=message):
        parse_target_set(data)


def test_unknown_preset_missing_doi_and_repeated_metric_are_rejected() -> None:
    """A target set needs a real preset, a DOI and one entry per metric."""
    source = _DATA["source"] | {"doi": ""}
    for change, message in (
        ({"preset": "No such neuron"}, "unknown preset"),
        ({"source": source}, "needs a DOI"),
        ({"target": _DATA["target"] * 2}, "no repeats"),
    ):
        with pytest.raises(ValueError, match=message):
            parse_target_set(_DATA | change)


def test_shipped_files_leave_values_that_depend_on_cell_size_unjudged() -> None:
    """Absolute resistance and current are informational in every target file."""
    sets = target_sets()

    assert len(sets) >= 2
    for targets in sets.values():
        for target in targets.targets:
            absolute = target.metric in ("input_resistance", "rheobase")
            assert target.informational == absolute, (targets.preset, target.metric)


@pytest.mark.parametrize(
    ("limit", "value", "expected"),
    [
        (None, 1.0, "pass"),
        (None, 2.1, "fail"),
        (None, None, "undefined"),
        (3.0, 1.0, "resolved_deviation"),
        (3.0, 2.5, "known_deviation"),
        (3.0, 3.1, "fail"),
        (3.0, -0.5, "fail"),
        (-1.0, -0.5, "known_deviation"),
        (-1.0, -1.1, "fail"),
        (-1.0, 2.5, "fail"),
    ],
)
def test_status_of_a_value_in_the_range_0_to_2(
    limit: float | None, value: float | None, expected: str
) -> None:
    """A known deviation covers its own side of the range, up to its limit.

    Args:
        limit: Limit of the known deviation, or ``None`` for none.
        value: The measured value.
        expected: The status.
    """
    known = None if limit is None else KnownDeviation("reason", limit)
    target = Target("half_width", 1.0, 0.5, 10, known_deviation=known)

    assert _status(target, value) == expected


def test_arguments_that_cannot_be_checked_are_errors() -> None:
    """Unknown names and presets without targets come back as error records."""
    preset = CORTICAL_PYRAMIDAL
    bad_type: Any = ["g_h"]
    for result, code in (
        (check_targets("No such neuron"), "unknown_preset"),
        (check_targets(PURKINJE), "no_targets"),
        (check_targets(preset, {"g_nope": 1.0}), "unknown_parameter"),
        (check_targets(preset, bad_type), "invalid_argument"),
    ):
        assert isinstance(result, ToolError)
        assert result.error == code
