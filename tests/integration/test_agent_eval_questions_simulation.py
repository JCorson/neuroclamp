"""Tests that the agent eval questions have sound answers with today's presets.

They pin no values, so retuning a preset only fails them when it makes a
question meaningless.
"""

from collections import Counter
from collections.abc import Callable

import pytest

from neuroclamp import (
    ClampRun,
    analyze_fi,
    analyze_run_sfa,
    build_protocol_from_preset,
    estimate_rheobase,
    find_resting_equilibrium,
    simulate_current_clamp,
    starting_state,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    FI_CURVE,
    SQUID_GIANT_AXON,
)
from tests.agent_evals import _ground_truth as gt
from tests.agent_evals._model import (
    Answer,
    LabelScale,
    NumericScale,
    Question,
    Reply,
    Status,
)
from tests.agent_evals._questions import QUESTIONS
from tests.agent_evals._scoring import Verdict, check_truth, score

_BY_ID = {question.id: question for question in QUESTIONS}
_YES_NO = [q for q in QUESTIONS if q.scale == LabelScale(("yes", "no"))]


def _score_value(question: Question, value: float) -> Verdict:
    """Score a numeric answer given in the unit the question asks for."""
    assert isinstance(question.scale, NumericScale)
    answer = Answer("", value, question.scale.unit, None)
    reply = Reply(Status.ANSWERED, answer, (), None, 0.0)
    return score(question, question.truth(), reply)


def _adaptation_index(name: str, current: float, duration: float) -> float:
    """Return the library's adaptation index for a step from rest."""
    run = gt.run_step(gt.preset_neuron(name), current, duration)
    curve = analyze_run_sfa(run).curve
    assert curve is not None and curve.adaptation_index is not None
    return curve.adaptation_index


def _preset_rheobase(name: str, **changes: float) -> float:
    """Return the rheobase read from the "F-I Curve" protocol preset."""
    neuron = gt.preset_neuron(name, **changes)
    protocol = build_protocol_from_preset(FI_CURVE, name)
    results = simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=starting_state(neuron)
    )
    run = ClampRun(neuron=neuron, protocol=protocol, results=results)
    estimate = estimate_rheobase(analyze_fi(run)).rheobase
    assert estimate is not None
    return estimate


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q.id)
def test_truth_can_score_its_question(question: Question) -> None:
    """Every truth is a finite number or one of the offered labels."""
    check_truth(question, question.truth())


def test_yes_no_answers_are_balanced() -> None:
    """Always giving the same answer cannot score well on yes/no questions."""
    answers = Counter(question.truth() for question in _YES_NO)
    assert min(answers["yes"], answers["no"]) >= 3


@pytest.mark.parametrize(
    ("question_id", "mistaken"),
    [
        ("squid-rheobase", lambda: _preset_rheobase(SQUID_GIANT_AXON)),
        ("fast-spiking-rheobase", lambda: _preset_rheobase(FAST_SPIKING_INTERNEURON)),
        (
            "ca1-doubled-leak-rheobase",
            lambda: _preset_rheobase(
                CA1_PYRAMIDAL, g_KL=2 * gt.conductance(CA1_PYRAMIDAL, "KL")
            ),
        ),
        (
            "ca1-doubled-leak-rheobase",
            lambda: gt.rheobase(gt.preset_neuron(CA1_PYRAMIDAL), 20.0),
        ),
        (
            "fast-spiking-low-potassium-rest",
            lambda: float(
                find_resting_equilibrium(gt.preset_neuron(FAST_SPIKING_INTERNEURON)).v
            ),
        ),
        ("fast-spiking-cooling-half-width", lambda: 1.0),
        (
            "dopaminergic-rate-without-ih",
            lambda: gt.spontaneous_rate(gt.preset_neuron(DOPAMINERGIC)),
        ),
        ("ca1-adaptation-index", lambda: _adaptation_index(CA1_PYRAMIDAL, 12.0, 300.0)),
        ("ca1-adaptation-index", lambda: _adaptation_index(CA1_PYRAMIDAL, 15.0, 500.0)),
        (
            "ca1-intact-resistance",
            lambda: gt.passive_resistance(gt.preset_neuron(CA1_PYRAMIDAL)),
        ),
        (
            "pyramidal-passive-resistance",
            lambda: gt.steady_resistance(gt.preset_neuron(CORTICAL_PYRAMIDAL), -0.5),
        ),
        (
            "relay-sag-ratio",
            lambda: 1.0 - float(_BY_ID["relay-sag-ratio"].truth()),
        ),
    ],
    ids=[
        "squid-coarse-steps",
        "fast-spiking-coarse-steps",
        "ca1-coarse-steps",
        "ca1-unmodified",
        "fast-spiking-unmodified",
        "fast-spiking-not-cooled",
        "dopaminergic-unmodified",
        "ca1-short-step",
        "ca1-stronger-step",
        "ca1-passive",
        "pyramidal-intact",
        "relay-inverse-ratio",
    ],
)
def test_mistaken_approach_is_scored_wrong(
    question_id: str, mistaken: Callable[[], float]
) -> None:
    """The tolerance excludes the mistake that the question is meant to catch."""
    assert _score_value(_BY_ID[question_id], mistaken()) is Verdict.WRONG


def test_slope_questions_need_different_answers() -> None:
    """The label for "no change" is not right for both slope questions.

    Doubling the K⁺ leak leaves the slope nearly unchanged, so that question
    alone would not notice an agent that never changed the conductance.
    """
    leak = _BY_ID["ca1-doubled-leak-slope"].truth()
    assert leak != _BY_ID["ca1-kca-block-slope"].truth()
