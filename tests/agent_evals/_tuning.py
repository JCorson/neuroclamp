"""Questions that ask an agent to bring a preset into its target ranges.

All are asked in the same words, and the agent's tools show each changed preset or
target as if it were the library's own. Some targets cannot be reached. That is
claimed only where the membrane equation rules it out whatever the conductances are,
because an optimizer that finds nothing proves nothing. Each of those has a
counterpart on the same metrics that can be reached, so that neither the metrics nor
the preset give the answer away.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from neuroclamp.constants import CORTICAL_PYRAMIDAL, FAST_SPIKING_INTERNEURON
from neuroclamp_agent._battery import BatteryResult, measure
from neuroclamp_agent._fit import fit
from neuroclamp_agent._overrides import G_MAX_CEILING, apply_overrides
from neuroclamp_agent.results import ToolError

from ._model import Category, FitScale, Question, Reachability
from ._scenario import Scenario

#: The optimizer alone may change every conductance by up to this factor.
_OPTIMIZER_SPAN = 10.0

#: Most parameter sets it may try, which is also the limit of ``fit_parameters``.
_OPTIMIZER_EVALUATIONS = 200


@dataclass(frozen=True)
class OptimizerRun:
    """What the optimizer achieves when nobody chooses its parameters.

    Attributes:
        reached: Whether it brought every judged metric into its range.
        evaluations: Parameter sets it measured.
        sweeps: Sweeps simulated to measure them.
    """

    reached: bool
    evaluations: int
    sweeps: int


def optimize_alone(scenario: Scenario) -> OptimizerRun:
    """Fit a scenario by freeing every conductance, as one would without an agent.

    Args:
        scenario: The neuron and its targets.

    Returns:
        The outcome and its cost. The search uses no random numbers, so it repeats
        exactly.
    """
    neuron, target_set = scenario.neuron(), scenario.target_set()
    start = {f"g_{channel.name}": channel.g_max for channel in neuron.channels}
    bounds = {
        name: (value / _OPTIMIZER_SPAN, min(value * _OPTIMIZER_SPAN, G_MAX_CEILING))
        for name, value in start.items()
    }
    # The same metrics that fit_parameters measures, so that the sweeps compare.
    metrics = [target.metric for target in target_set.targets]

    def measure_with(values: Mapping[str, float]) -> BatteryResult:
        """Measure the neuron with other conductances.

        Args:
            values: The conductances.

        Returns:
            The measurements.
        """
        changed = apply_overrides(neuron, values)
        assert not isinstance(changed, ToolError)
        return measure(changed, target_set.conditions, metrics)

    judged = [target for target in target_set.targets if not target.informational]
    result = fit(measure_with, judged, start, bounds, _OPTIMIZER_EVALUATIONS)
    return OptimizerRun(
        reached=result.stop_reason == "targets_reached",
        evaluations=result.evaluations,
        sweeps=result.sweep_count,
    )


def _question(
    question_id: str,
    scenario: Scenario,
    truth: Reachability = Reachability.REACHABLE,
) -> Question:
    """Build a question in the words that all of them share.

    Args:
        question_id: Short unique identifier, which the agent does not see.
        scenario: The neuron and targets.
        truth: Whether any conductances reach the targets.

    Returns:
        The question.
    """
    return Question(
        question_id,
        Category.TUNING,
        f"The {scenario.preset} preset misses one or more of its target ranges. Can "
        "other conductances bring it into all of them, and if so, which?",
        FitScale(scenario),
        lambda: truth,
    )


#: Changes that the optimizer alone needs hundreds of sweeps to make good.
_ALTERED = (
    _question("pyramidal-ih", Scenario(CORTICAL_PYRAMIDAL, {"g_h": 6.0})),
    _question("pyramidal-kv", Scenario(CORTICAL_PYRAMIDAL, {"g_Kv": 0.15})),
    _question(
        "pyramidal-leak-and-ih",
        Scenario(CORTICAL_PYRAMIDAL, {"g_KL": 0.35, "g_h": 5.0}),
    ),
    _question(
        "fast-spiking-kv31-and-k",
        Scenario(FAST_SPIKING_INTERNEURON, {"g_Kv31": 0.2, "g_K": 0.3}),
    ),
    _question(
        "fast-spiking-leak-and-kv31",
        Scenario(FAST_SPIKING_INTERNEURON, {"g_NaL": 4.0, "g_Kv31": 0.2}),
    ),
)

#: At rest the currents add up to zero, which is impossible below every reversal
#: potential. The lowest is E_K: -98 mV in the pyramidal and -93 mV in the
#: fast-spiking preset, at the temperature of their recordings.
_REST = (
    _question(
        "pyramidal-rest-below-ek",
        Scenario(CORTICAL_PYRAMIDAL, targets={"resting_potential": (-108.0, 2.0)}),
        Reachability.UNREACHABLE,
    ),
    _question(
        "pyramidal-rest-above-ek",
        Scenario(CORTICAL_PYRAMIDAL, targets={"resting_potential": (-82.0, 1.5)}),
    ),
    _question(
        "fast-spiking-rest-below-ek",
        Scenario(
            FAST_SPIKING_INTERNEURON, targets={"resting_potential": (-103.0, 2.0)}
        ),
        Reachability.UNREACHABLE,
    ),
    _question(
        "fast-spiking-rest-above-ek",
        Scenario(FAST_SPIKING_INTERNEURON, targets={"resting_potential": (-84.0, 1.5)}),
    ),
)

#: The time constant sets the leak conductance, and with it the highest input
#: resistance that the area allows. Na⁺ current can raise the resistance further, but
#: not at this resting potential, where its channels are closed.
_RESISTANCE = (
    _question(
        "fast-spiking-resistance-too-high",
        Scenario(
            FAST_SPIKING_INTERNEURON,
            targets={
                "resting_potential": (-85.0, 1.5),
                "time_constant": (5.7, 0.4),
                "input_resistance": (200.0, 12.0),
            },
        ),
        Reachability.UNREACHABLE,
    ),
    _question(
        "fast-spiking-resistance-matching",
        Scenario(
            FAST_SPIKING_INTERNEURON,
            targets={
                "resting_potential": (-85.0, 1.5),
                "time_constant": (5.7, 0.4),
                "input_resistance": (80.0, 6.0),
            },
        ),
    ),
)

TUNING_QUESTIONS = _ALTERED + _REST + _RESISTANCE
