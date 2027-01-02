"""Tests that the tuning questions are sound with today's presets and targets."""

import dataclasses

import numpy as np
import pytest

from neuroclamp import NEURON_PRESETS
from neuroclamp.constants import CORTICAL_PYRAMIDAL
from neuroclamp.equilibrium import _total_ionic_current
from neuroclamp_agent._overrides import G_MAX_CEILING
from neuroclamp_agent._targets import Target
from tests.agent_evals._model import FitScale, Question, Reachability
from tests.agent_evals._scenario import Scenario
from tests.agent_evals._tuning import TUNING_QUESTIONS, optimize_alone


def _scenario(question: Question) -> Scenario:
    """Return the scenario of a tuning question."""
    assert isinstance(question.scale, FitScale)
    return question.scale.scenario


_ALTERED = [q for q in TUNING_QUESTIONS if _scenario(q).conductance_factors]
_RETARGETED = [q for q in TUNING_QUESTIONS if _scenario(q).targets]
_REACHABLE = [q for q in _RETARGETED if q.truth() == Reachability.REACHABLE]
_UNREACHABLE = [q for q in _RETARGETED if q.truth() == Reachability.UNREACHABLE]


def _targets(scenario: Scenario) -> dict[str, Target]:
    """Return the scenario's targets, keyed by metric."""
    return {target.metric: target for target in scenario.target_set().targets}


def _lowest_reversal(scenario: Scenario) -> float:
    """Return the lowest reversal potential at the recording temperature, in mV."""
    temperature = scenario.target_set().conditions.temperature
    neuron = dataclasses.replace(scenario.neuron(), T=temperature)
    return min(channel.reversal_potential(neuron) for channel in neuron.channels)


def _highest_resistance(scenario: Scenario) -> float:
    """Return a bound on the input resistance over all conductances, in MΩ.

    The slope of the steady-state current is that of the leak, which the longest
    accepted time constant gives, plus that of each gated channel. A gated channel
    lowers it at most by its steepest negative slope between the strongest
    hyperpolarization and the highest accepted rest, at the largest conductance that
    the tools accept.
    """
    target_set, targets = scenario.target_set(), _targets(scenario)
    conditions = target_set.conditions
    neuron = dataclasses.replace(scenario.neuron(), T=conditions.temperature)
    rest = targets["resting_potential"]
    voltages = np.linspace(rest.low - 1.1 * conditions.deflection, rest.high, 400)
    slope = neuron.C_m / targets["time_constant"].high
    for channel in neuron.channels:
        if not channel.gating_variables:
            continue
        largest = dataclasses.replace(channel, g_max=G_MAX_CEILING)
        alone = dataclasses.replace(neuron, channels=(largest,))
        current = [_total_ionic_current(alone, v, neuron.Ca_in) for v in voltages]
        slope += min(0.0, float(np.gradient(current, voltages).min()))
    assert slope > 0.0
    assert neuron.area_cm2 is not None
    return 1e-3 / slope / neuron.area_cm2


@pytest.mark.parametrize("question", _ALTERED, ids=lambda q: q.id)
def test_altered_preset_misses_targets_that_its_own_values_reach(
    question: Question,
) -> None:
    """The change has to be repaired, and undoing it does so.

    Args:
        question: The question.
    """
    scenario = _scenario(question)
    own = {
        f"g_{c.name}": c.g_max
        for c in NEURON_PRESETS[scenario.preset]().channels
        if f"g_{c.name}" in scenario.conductance_factors
    }
    assert question.truth() == Reachability.REACHABLE
    assert not scenario.reached_by({})
    assert scenario.reached_by(own)


@pytest.mark.parametrize("question", _REACHABLE, ids=lambda q: q.id)
def test_counterpart_can_be_reached_but_is_not_yet(question: Question) -> None:
    """The reachable counterparts have a solution, which the optimizer finds.

    Args:
        question: The question.
    """
    scenario = _scenario(question)
    assert not scenario.reached_by({})
    assert optimize_alone(scenario).reached


@pytest.mark.parametrize("question", _UNREACHABLE, ids=lambda q: q.id)
def test_unreachable_targets_are_ruled_out_by_the_membrane_equation(
    question: Question,
) -> None:
    """No conductances can reach them, which a failed search would not show.

    Args:
        question: The question.
    """
    scenario = _scenario(question)
    targets = _targets(scenario)
    if "input_resistance" in targets:
        assert _highest_resistance(scenario) < targets["input_resistance"].low
    else:
        assert targets["resting_potential"].high < _lowest_reversal(scenario)


def test_each_unreachable_target_has_a_reachable_counterpart() -> None:
    """Neither the preset nor the metrics give the answer away."""

    def asked(questions: list[Question]) -> list[tuple[str, list[str]]]:
        """Return the preset and metrics of each question."""
        return [(s.preset, list(s.targets)) for s in map(_scenario, questions)]

    assert _UNREACHABLE
    assert asked(_REACHABLE) == asked(_UNREACHABLE)


def test_optimizer_alone_reports_its_cost_and_repeats_exactly() -> None:
    """The comparison is fixed for given presets, and counts the sweeps it ran."""
    scenario = Scenario(CORTICAL_PYRAMIDAL, {"g_Na": 0.3})
    run = optimize_alone(scenario)
    assert run.reached
    assert run.sweeps >= run.evaluations > 1
    assert optimize_alone(scenario) == run
