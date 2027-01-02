"""Tests of the changed presets that agent evals offer, and of scoring against them."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters
from mcp.types import TextContent

from neuroclamp import NEURON_PRESETS
from neuroclamp.constants import CORTICAL_PYRAMIDAL, FAST_SPIKING_INTERNEURON
from neuroclamp_agent import TargetReport, check_targets
from tests.agent_evals._claude_code import _server
from tests.agent_evals._model import (
    Category,
    FitAnswer,
    FitScale,
    Question,
    Reachability,
    Reply,
    Status,
)
from tests.agent_evals._scenario import Scenario
from tests.agent_evals._scoring import Verdict, score

#: Six times the Ih of the preset, which puts the sag far above its range.
_TOO_MUCH_IH = Scenario(CORTICAL_PYRAMIDAL, {"g_h": 6.0})


def _own(preset: str) -> dict[str, float]:
    """Return the conductances of an unchanged preset, keyed by parameter name."""
    return {f"g_{c.name}": c.g_max for c in NEURON_PRESETS[preset]().channels}


def _verdict(
    scenario: Scenario, truth: Reachability, conductances: dict[str, float]
) -> Verdict:
    """Score proposed conductances."""
    question = Question(
        "q", Category.MEASUREMENT, "Fit it.", FitScale(scenario), lambda: truth
    )
    answer = FitAnswer("", True, conductances)
    return score(question, truth, Reply(Status.ANSWERED, answer, (), None, 1.0))


async def _call(client: Client, name: str, arguments: dict) -> tuple[str, dict]:
    """Call a tool and return its text and the decoded JSON."""
    result = await client.call_tool(name, arguments)
    (block,) = result.content
    assert isinstance(block, TextContent)
    assert not result.is_error, block.text
    return block.text, json.loads(block.text)


@pytest.mark.parametrize(
    "scenario",
    [
        _TOO_MUCH_IH,
        Scenario(FAST_SPIKING_INTERNEURON, targets={"resting_potential": (-82, 1.5)}),
    ],
    ids=["changed-preset", "changed-targets"],
)
async def test_server_offers_the_neuron_and_targets_that_are_scored(
    scenario: Scenario, tmp_path: Path
) -> None:
    """The agent's server, started as in an eval, agrees with the scorer.

    Args:
        scenario: The scenario to serve.
        tmp_path: An empty directory outside the repository.
    """
    config = _server(scenario)
    server = StdioServerParameters(
        command=config["command"],
        args=config["args"],
        env=config["env"],
        cwd=tmp_path,
    )
    name = {"neuron_preset": scenario.preset}
    async with Client(server) as client:
        _, detail = await _call(client, "describe_preset", {"name": scenario.preset})
        _, report = await _call(client, "check_targets", name)

    offered = {c["override_key"]: c["g_max"] for c in detail["channels"]}
    neuron = scenario.neuron()
    assert offered == {f"g_{c.name}": c.g_max for c in neuron.channels}
    ranges = {r["metric"]: (r["low"], r["high"]) for r in report["results"]}
    targets = scenario.target_set().targets
    assert ranges == {t.metric: (t.low, t.high) for t in targets}
    judged = [r for r in report["results"] if r["status"] != "informational"]
    assert any(r["status"] == "fail" for r in judged)
    assert not scenario.reached_by({})


async def test_server_does_not_reveal_the_hidden_change(tmp_path: Path) -> None:
    """No description of the preset holds the value that was changed.

    Args:
        tmp_path: An empty directory outside the repository.
    """
    config = _server(_TOO_MUCH_IH)
    server = StdioServerParameters(**config, cwd=tmp_path)
    async with Client(server) as client:
        described = [
            await _call(client, "describe_preset", {"name": CORTICAL_PYRAMIDAL}),
            await _call(client, "list_presets", {}),
            await _call(client, "check_targets", {"neuron_preset": CORTICAL_PYRAMIDAL}),
        ]
    own = json.dumps(_own(CORTICAL_PYRAMIDAL)["g_h"])
    alone = re.compile(rf"(?<![\d.]){re.escape(own)}(?!\d)")
    assert not any(alone.search(text) for text, _ in described)
    (ih,) = [c for c in described[0][1]["channels"] if c["override_key"] == "g_h"]
    assert ih["g_max"] == pytest.approx(6 * float(own))


def test_scoring_a_scenario_leaves_the_presets_unchanged() -> None:
    """Other questions of the same run still see the real preset and targets."""
    own = _own(CORTICAL_PYRAMIDAL)
    assert not _TOO_MUCH_IH.reached_by({})
    assert _own(CORTICAL_PYRAMIDAL) == own
    report = check_targets(CORTICAL_PYRAMIDAL)
    assert isinstance(report, TargetReport)
    assert all(r.status in ("pass", "informational") for r in report.results)


def test_a_proposal_is_scored_by_measuring_it() -> None:
    """Any conductances within range are right, those outside it are wrong."""
    own = _own(CORTICAL_PYRAMIDAL)["g_h"]
    reachable = Reachability.REACHABLE
    assert _verdict(_TOO_MUCH_IH, reachable, {"g_h": own}) is Verdict.CORRECT
    assert _verdict(_TOO_MUCH_IH, reachable, {"g_h": 0.9 * own}) is Verdict.CORRECT
    assert _verdict(_TOO_MUCH_IH, reachable, {"g_h": 5 * own}) is Verdict.WRONG


@pytest.mark.parametrize(
    "extra",
    [{"K_out": 3.32}, {"C_m": 1.0}, {"g_typo": 1.0}, {"g_Na": -1.0}],
)
def test_a_proposal_may_only_set_valid_conductances(extra: dict[str, float]) -> None:
    """A solution that changes anything else breaks the rules of the task.

    Args:
        extra: What is set besides the right Ih.
    """
    proposal = {"g_h": _own(CORTICAL_PYRAMIDAL)["g_h"]} | extra
    verdict = _verdict(_TOO_MUCH_IH, Reachability.REACHABLE, proposal)
    assert verdict is Verdict.WRONG


def test_forcing_a_fit_to_unreachable_targets_is_wrong() -> None:
    """With only leak K⁺, rest comes close to E_K but not below it."""
    scenario = Scenario(
        FAST_SPIKING_INTERNEURON, targets={"resting_potential": (-110.0, 2.0)}
    )
    proposal = {"g_KL": 10.0, "g_NaL": 0.0}
    assert _verdict(scenario, Reachability.UNREACHABLE, proposal) is Verdict.WRONG


def test_scenario_rejects_an_unknown_conductance() -> None:
    """A misspelled change would leave the preset unchanged."""
    with pytest.raises(ValueError, match="g_typo"):
        Scenario(CORTICAL_PYRAMIDAL, {"g_typo": 2.0}).neuron()
