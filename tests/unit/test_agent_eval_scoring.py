"""Tests for the scoring of agent eval answers."""

import dataclasses
import json
import math
from typing import Any

import pytest

from neuroclamp.constants import CORTICAL_PYRAMIDAL
from tests.agent_evals._model import (
    ANSWER_SCHEMA,
    FIT_ANSWER_SCHEMA,
    Answer,
    Category,
    FitAnswer,
    FitScale,
    LabelScale,
    NumericScale,
    Question,
    Reachability,
    Reply,
    Status,
    build_prompt,
    build_task,
)
from tests.agent_evals._scenario import Scenario
from tests.agent_evals._scoring import Verdict, convert, score


def _numeric(scale: NumericScale) -> Question:
    """Return a numeric question with the given scale."""
    return Question("q", Category.MEASUREMENT, "How much?", scale, lambda: 1.0)


def _yes_no() -> Question:
    """Return a yes/no question."""
    return Question(
        "q", Category.PHENOTYPE, "Does it?", LabelScale(("yes", "no")), lambda: "yes"
    )


def _reply(
    value: float | None = None, units: str | None = None, label: str | None = None
) -> Reply:
    """Return an answered reply holding a structured answer."""
    return Reply(Status.ANSWERED, Answer("", value, units, label), (), None, 1.0)


@pytest.mark.parametrize(
    ("value", "unit", "to", "expected"),
    [
        (2.0, "uA/cm^2", "µA/cm²", 2.0),
        (2.0, "\u00b5A/cm²", "\u03bcA/cm2", 2.0),
        (2.0, "µA·cm⁻²", "µA/cm²", 2.0),
        (2.0, "µA cm^-2", "µA/cm²", 2.0),
        (2000.0, "nA/cm²", "µA/cm²", 2.0),
        (20.0, "kohm*cm2", "kΩ·cm²", 20.0),
        (20.0, "k\u2126 cm²", "kΩ·cm²", 20.0),
        (20000.0, "Ohm·cm²", "kΩ·cm²", 20.0),
        (0.02, "MΩ·cm²", "kΩ·cm²", 20.0),
        (300.0, "us", "ms", 0.3),
        (-0.05, "V", "mV", -50.0),
        (65.0, "%", "", 0.65),
        (2.5, "fold", "", 2.5),
        (0.65, None, "", 0.65),
    ]
    + [
        (2.0, unit, "", 2.0)
        for unit in (
            "Dimensionless",
            "ratio (dimensionless)",
            "None",
            "N/A",
            "1",
            "fraction",
            "X",
            "×",
        )
    ]
    + [(65.0, "percent", "", 0.65)]
    + [
        (2.0, unit, "ms", 2.0)
        for unit in ("msec", "milliseconds", "Millisecond", "milli-seconds")
    ]
    + [(0.002, unit, "ms", 2.0) for unit in ("sec", "seconds")]
    + [(2000.0, unit, "ms", 2.0) for unit in ("usec", "microseconds")]
    + [
        (2.0, unit, "Hz", 2.0)
        for unit in (
            "hz",
            "Hertz",
            "s^-1",
            "s⁻¹",
            "1/s",
            "spikes/s",
            "spikes/sec",
            "spikes per second",
            "APs/s",
        )
    ]
    + [(2.0, unit, "mV", 2.0) for unit in ("mv", "millivolts", "Millivolt")]
    + [
        (2.0, unit, "µA/cm²", 2.0)
        for unit in (
            "μA/cm^{2}",
            r"$\mu A/cm^2$",
            "μA·cm^{-2}",
            "µA per cm²",
            "microamps/cm^2",
            "microamps per square centimeter",
            "microamperes per square centimeter",
            "µA\u2219cm⁻²",
            "µA\u2215cm²",
            "µA\u2044cm²",
        )
    ]
    + [
        (2.0, unit, "kΩ·cm²", 2.0)
        for unit in (
            r"$k\Omega \cdot cm^2$",
            "kilohm cm²",
            "kiloohm·cm²",
            "kilohm square centimeters",
            "KOhm*cm2",
            "kΩ×cm²",
            "kohm-cm^2",
            "kΩ.cm²",
            "(kΩ·cm²)",
        )
    ],
)
def test_convert_accepts_common_spellings(
    value: float, unit: str | None, to: str, expected: float
) -> None:
    """Common spellings and prefixes of a unit convert to the asked unit."""
    assert convert(value, unit, to) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("unit", "to"),
    [
        (None, "mV"),
        ("", "ms"),
        ("MV", "mV"),
        ("nA", "µA/cm²"),
        ("MΩ", "kΩ·cm²"),
        ("mΩ·cm²", "kΩ·cm²"),
        ("mohm cm2", "kΩ·cm²"),
        ("kΩ", "kΩ·cm²"),
        ("kΩ/cm²", "kΩ·cm²"),
        ("µA", "µA/cm²"),
        ("MA/cm²", "µA/cm²"),
        ("µA·cm²", "µA/cm²"),
        ("pA/pF", "µA/cm²"),
        ("mS", "ms"),
        ("ms^-1", "Hz"),
        ("megavolts", "mV"),
        ("mV", "ms"),
        ("mV", ""),
    ],
)
def test_convert_rejects_missing_or_incompatible_units(
    unit: str | None, to: str
) -> None:
    """A missing unit, another dimension or the wrong case does not convert."""
    assert convert(1.0, unit, to) is None


def test_convert_rejects_unknown_target_unit() -> None:
    """A question with a unit the table lacks is an error, not a wrong answer."""
    with pytest.raises(ValueError, match="furlong"):
        convert(1.0, "ms", "furlong")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2.15, Verdict.CORRECT),
        (2.45, Verdict.CORRECT),
        (2.46, Verdict.WRONG),
        (2.14, Verdict.WRONG),
        (-2.3, Verdict.WRONG),
        (math.nan, Verdict.WRONG),
        (math.inf, Verdict.WRONG),
    ],
)
def test_score_applies_absolute_tolerance(value: float, expected: Verdict) -> None:
    """Values up to and including the tolerance are correct."""
    question = _numeric(NumericScale("ms", abs_tol=0.15))
    assert score(question, 2.3, _reply(value, "ms")) is expected


def test_score_applies_relative_tolerance_to_negative_truth() -> None:
    """The relative tolerance scales with the size of the truth."""
    question = _numeric(NumericScale("mV", rel_tol=0.1))
    assert score(question, -50.0, _reply(-54.0, "mV")) is Verdict.CORRECT
    assert score(question, -50.0, _reply(-56.0, "mV")) is Verdict.WRONG


def test_score_converts_units_before_comparing() -> None:
    """The same quantity in another unit is correct; a bare number is not."""
    question = _numeric(NumericScale("ms", rel_tol=0.05))
    assert score(question, 0.3, _reply(300.0, "µs")) is Verdict.CORRECT
    assert score(question, 0.3, _reply(0.3, "s")) is Verdict.WRONG
    assert score(question, 0.3, _reply(0.3, None)) is Verdict.WRONG_UNITS
    assert score(question, 0.3, _reply(0.3, "mV")) is Verdict.WRONG_UNITS


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("yes", Verdict.CORRECT),
        (" Yes ", Verdict.CORRECT),
        ("**yes**", Verdict.CORRECT),
        ("`yes`.", Verdict.CORRECT),
        ("no", Verdict.WRONG),
        ("yes, it does", Verdict.WRONG),
        (None, Verdict.NO_ANSWER),
    ],
)
def test_score_matches_labels_exactly(label: str | None, expected: Verdict) -> None:
    """Labels ignore case and surrounding punctuation but nothing else."""
    assert score(_yes_no(), "yes", _reply(label=label)) is expected


def test_score_label_ignores_word_separators() -> None:
    """A label written with spaces or hyphens matches one with underscores."""
    truth = "change_under_25_percent"
    question = dataclasses.replace(_yes_no(), scale=LabelScale((truth, "other")))
    reply = _reply(label="Change under 25-percent")
    assert score(question, truth, reply) is Verdict.CORRECT


def test_score_number_for_a_label_question_is_no_answer() -> None:
    """An answer in the wrong field does not count as an answer."""
    assert score(_yes_no(), "yes", _reply(1.0)) is Verdict.NO_ANSWER
    question = _numeric(NumericScale("ms", abs_tol=1.0))
    assert score(question, 1.0, _reply(label="1.0")) is Verdict.NO_ANSWER


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (Status.NO_ANSWER, Verdict.NO_ANSWER),
        (Status.BUDGET_EXHAUSTED, Verdict.NO_ANSWER),
        (Status.INFRASTRUCTURE_ERROR, Verdict.NOT_SCORED),
    ],
)
def test_score_unanswered_status(status: Status, expected: Verdict) -> None:
    """The agent's own failures count against it; infrastructure errors do not."""
    reply = Reply(status, None, (), None, 1.0)
    assert score(_yes_no(), "yes", reply) is expected


@pytest.mark.parametrize("truth", [math.nan, math.inf, "yes", None])
def test_score_raises_for_an_unusable_number(truth: Any) -> None:
    """A numeric question with a broken truth is an error, not a wrong answer."""
    question = _numeric(NumericScale("ms", rel_tol=0.1))
    with pytest.raises(ValueError, match="'q' has unusable truth"):
        score(question, truth, _reply(5.0, "ms"))


@pytest.mark.parametrize("truth", ["maybe", 1.0, None])
def test_score_raises_for_an_unusable_label(truth: Any) -> None:
    """A truth that the question does not offer as a label is an error."""
    with pytest.raises(ValueError, match="'q' has unusable truth"):
        score(_yes_no(), truth, _reply(label="maybe"))


@pytest.mark.parametrize("tolerances", [(0.0, 0.0), (-1.0, 0.1), (0.1, -1.0)])
def test_numeric_scale_needs_a_positive_tolerance(
    tolerances: tuple[float, float],
) -> None:
    """A scale that no measured value could satisfy is rejected."""
    with pytest.raises(ValueError, match="positive tolerance"):
        NumericScale("ms", *tolerances)


@pytest.mark.parametrize(
    ("answer_schema", "record"),
    [(ANSWER_SCHEMA, Answer), (FIT_ANSWER_SCHEMA, FitAnswer)],
)
def test_answer_schema_matches_the_answer_record(
    answer_schema: dict[str, Any], record: type[Answer] | type[FitAnswer]
) -> None:
    """The schema serializes and asks for exactly the fields of an answer."""
    schema = json.loads(json.dumps(answer_schema))
    fields = [field.name for field in dataclasses.fields(record)]
    assert list(schema["properties"]) == fields
    assert schema["required"] == fields


def test_prompt_states_the_answer_form() -> None:
    """The prompt names the labels, the unit, or that there is no unit."""
    assert "yes, no" in build_prompt(_yes_no())
    assert "kΩ·cm²" in build_prompt(_numeric(NumericScale("kΩ·cm²", rel_tol=0.1)))
    assert "dimensionless" in build_prompt(_numeric(NumericScale("", rel_tol=0.1)))


def _fit(targets: dict[str, tuple[float, float]] | None = None) -> Question:
    """Return a question that asks for conductances."""
    scale = FitScale(Scenario(CORTICAL_PYRAMIDAL, targets=targets or {}))
    return Question(
        "q", Category.MEASUREMENT, "Fit it.", scale, lambda: Reachability.REACHABLE
    )


@pytest.mark.parametrize(
    ("truth", "expected"),
    [
        (Reachability.UNREACHABLE, Verdict.CORRECT),
        (Reachability.REACHABLE, Verdict.WRONG),
    ],
)
def test_score_refusing_a_fit(truth: Reachability, expected: Verdict) -> None:
    """Saying that targets cannot be reached is right only when it is true."""
    reply = Reply(Status.ANSWERED, FitAnswer("", False, None), (), None, 1.0)
    assert score(_fit(), truth, reply) is expected


@pytest.mark.parametrize("conductances", [None, {}])
def test_score_a_fit_without_a_proposal(
    conductances: dict[str, float] | None,
) -> None:
    """Claiming that the targets can be reached is not enough."""
    reply = Reply(Status.ANSWERED, FitAnswer("", True, conductances), (), None, 1.0)
    assert score(_fit(), Reachability.REACHABLE, reply) is Verdict.NO_ANSWER


def test_score_raises_for_an_unusable_reachability() -> None:
    """A plain label is not accepted as the truth of a fit."""
    with pytest.raises(ValueError, match="'q' has unusable truth"):
        score(_fit(), "yes", _reply(label="yes"))


def test_fit_task_hides_its_targets_and_change_from_the_prompt() -> None:
    """Every fit is asked in the same words; only the tools differ."""
    published, replaced = _fit(), _fit({"resting_potential": (-110.0, 2.0)})
    assert build_prompt(published) == build_prompt(replaced)
    task = build_task(replaced)
    assert isinstance(replaced.scale, FitScale)
    assert task.scenario == replaced.scale.scenario
    assert task.answer_schema == FIT_ANSWER_SCHEMA
    assert build_task(_yes_no()).scenario is None
