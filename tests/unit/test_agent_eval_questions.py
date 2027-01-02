"""Tests for the agent eval questions that run no simulation."""

from collections import Counter

import pytest

from neuroclamp import NEURON_PRESET_NAMES, PROTOCOL_PRESET_NAMES
from neuroclamp_agent import tools
from tests.agent_evals._model import (
    Category,
    LabelScale,
    NumericScale,
    Question,
    build_prompt,
)
from tests.agent_evals._questions import QUESTIONS
from tests.agent_evals._report import question_set_id
from tests.agent_evals._scoring import convert
from tests.agent_evals._tuning import TUNING_QUESTIONS


def _id(question: Question) -> str:
    """Return a question's ID, to name its test case."""
    return question.id


def test_question_set_covers_every_category() -> None:
    """There are at least 20 distinct questions, several in each category.

    Tuning has its own set.
    """
    assert question_set_id(QUESTIONS)
    assert len(QUESTIONS) >= 20
    counts = Counter(question.category for question in QUESTIONS)
    assert min(counts[category] for category in set(Category) - {Category.TUNING}) >= 4


@pytest.mark.parametrize("question", QUESTIONS, ids=_id)
def test_prompt_is_answerable_but_does_not_name_the_method(question: Question) -> None:
    """A prompt names its preset and leaves the protocol and tools open."""
    prompt = build_prompt(question)
    if question.id != "narrowest-spike":
        assert any(name in prompt for name in NEURON_PRESET_NAMES)
    # One-word tool names, such as "impedance", are also ordinary words.
    tool_names = [name for name in tools.__all__ if "_" in name]
    assert not any(name in question.text for name in tool_names)
    assert not any(name in question.text for name in PROTOCOL_PRESET_NAMES)


@pytest.mark.parametrize("question", QUESTIONS, ids=_id)
def test_scale_is_usable(question: Question) -> None:
    """A question asks for a known unit or offers distinct labels."""
    if isinstance(question.scale, NumericScale):
        unit = question.scale.unit
        assert convert(1.0, unit, unit) == pytest.approx(1.0)
    else:
        assert isinstance(question.scale, LabelScale)
        assert len(set(question.scale.labels)) == len(question.scale.labels) >= 2


def test_tuning_prompts_differ_only_in_the_preset() -> None:
    """The words cannot tell a reachable target from an unreachable one."""
    assert question_set_id(TUNING_QUESTIONS)
    truths: dict[str, set[float | str]] = {}
    for question in TUNING_QUESTIONS:
        truths.setdefault(build_prompt(question), set()).add(question.truth())
    assert len(truths) == 2
    assert all(len(answers) == 2 for answers in truths.values())
