"""Tests for the agent eval report."""

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, get_args, get_type_hints

import pytest

from neuroclamp.constants import CORTICAL_PYRAMIDAL
from neuroclamp_agent import tools
from tests.agent_evals._model import (
    SIMULATION_TOOLS,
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
    ToolCall,
    Usage,
)
from tests.agent_evals._report import (
    EvalReport,
    ItemResult,
    RunMetadata,
    effort,
    format_markdown,
    grade,
    question_set_id,
    write_report,
)
from tests.agent_evals._scenario import Scenario
from tests.agent_evals._scoring import Verdict
from tests.agent_evals._tuning import OptimizerRun

_NUMERIC = Question(
    "tau",
    Category.MEASUREMENT,
    "What is the time constant?",
    NumericScale("ms", rel_tol=0.1),
    lambda: 10.0,
)
_LABEL = Question(
    "sag", Category.PHENOTYPE, "Is there sag?", LabelScale(("yes", "no")), lambda: "yes"
)
_CALLS = (
    ToolCall("list_presets", {}, ok=True),
    ToolCall("run_current_clamp", {"preset": "TRN"}, ok=True, sweeps=5),
    ToolCall("run_current_clamp", {"preset": "typo"}, ok=False),
    ToolCall("hyperpolarization", {"run_id": "run-1"}, ok=True),
)
_USAGE = Usage(100, 20, 1000, 300, cost_usd=0.25)


def _answered(
    value: float | None = None, units: str | None = None, label: str | None = None
) -> Reply:
    """Return an answered reply with some tool calls and usage."""
    answer = Answer("Because.", value, units, label)
    return Reply(Status.ANSWERED, answer, _CALLS, _USAGE, 2.0)


def _report(*replies: tuple[Question, Reply]) -> EvalReport:
    """Return a report that grades each reply against its question's truth."""
    metadata = RunMetadata(
        started_at="2026-01-02T03:04:05Z",
        target="fake",
        model="model-1",
        client={"client_version": "9.9"},
        neuroclamp_version="0.0.0",
        git_commit="0123456789abcdef",
        git_dirty=False,
        question_set=question_set_id([_NUMERIC, _LABEL]),
        repeats=1,
    )
    return EvalReport(metadata, tuple(grade(q, q.truth(), r) for q, r in replies))


def _failed() -> Reply:
    """Return a reply that never reached the agent."""
    return Reply(Status.INFRASTRUCTURE_ERROR, None, (), None, 0.5, "not logged in")


def test_accuracy_leaves_out_items_that_were_not_scored() -> None:
    """An infrastructure error makes a run incomplete but not less accurate."""
    report = _report(
        (_NUMERIC, _answered(10.5, "ms")),
        (_LABEL, _answered(label="no")),
        (_LABEL, _failed()),
    )
    assert report.overall.accuracy == pytest.approx(0.5)
    assert report.overall.scored == 2
    assert not report.complete
    assert report.by_category[Category.MEASUREMENT].accuracy == pytest.approx(1.0)
    assert report.by_category[Category.PHENOTYPE].accuracy == pytest.approx(0.0)
    assert Category.COMPARISON not in report.by_category


def test_accuracy_is_undefined_when_nothing_was_scored() -> None:
    """A run with only infrastructure errors has no accuracy."""
    report = _report((_LABEL, _failed()))
    assert report.overall.accuracy is None
    assert "none scored" in format_markdown(report)


def test_effort_counts_successful_simulations_apart_from_other_calls() -> None:
    """Only successful simulation calls count as simulations."""
    total = effort([_answered(label="yes"), _answered(label="yes"), _failed()])
    assert (total.simulations, total.sweeps) == (2, 10)
    assert (total.tool_calls, total.failed_tool_calls) == (8, 2)
    assert (total.input_tokens, total.output_tokens) == (2800, 40)
    assert total.cost_usd == pytest.approx(0.5)
    assert total.duration_s == pytest.approx(4.5)


def test_simulation_tools_match_the_agent_tools() -> None:
    """Every agent tool that reports simulated sweeps is counted as a simulation."""
    runners = {
        name
        for name in tools.__all__
        for result in get_args(get_type_hints(getattr(tools, name))["return"])
        if "sweep_count" in getattr(result, "__dataclass_fields__", {})
    }
    assert runners == SIMULATION_TOOLS


def test_write_report_stores_summary_and_items(tmp_path: Path) -> None:
    """The JSON file holds what is needed to audit and compare a run."""
    report = _report(
        (_NUMERIC, _answered(math.nan, "ms")), (_LABEL, _answered(label="yes"))
    )
    path = write_report(report, tmp_path / "results")
    stored = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "2026-01-02T030405Z-fake-model-1.json"
    assert stored["metadata"]["client"] == {"client_version": "9.9"}
    assert stored["summary"]["accuracy"] == pytest.approx(0.5)
    assert stored["summary"]["by_category"]["phenotype"] == {"correct": 1, "scored": 1}
    assert stored["summary"]["effort"]["simulations"] == 2
    numeric, label = stored["items"]
    assert numeric["reply"]["answer"]["value"] is None
    assert (numeric["truth"], numeric["tolerance"]) == (10.0, 1.0)
    assert label["verdict"] == "correct"
    assert label["reply"]["tool_calls"][1]["arguments"] == {"preset": "TRN"}


def test_markdown_has_one_row_per_item() -> None:
    """The table shows each verdict and keeps cell text on one row."""
    report = _report(
        (_NUMERIC, _answered(10.5, "ms")),
        (_LABEL, _answered(label="a|b\nc")),
        (_LABEL, _failed()),
    )
    lines = format_markdown(report).splitlines()
    rows = [line for line in lines if line.startswith(("| tau", "| sag"))]
    assert lines[0] == "**Accuracy: 1/2 (50%)**, 1 not scored"
    assert (
        rows[0] == "| tau | correct | 10.5 ms | 10 ± 1 ms | 1 | 4 | 1,400 in, 20 out |"
    )
    assert r"a\|b c" in rows[1]
    assert "not_scored | infrastructure_error" in rows[2]


def test_markdown_shows_the_scored_field_and_missing_usage() -> None:
    """A stray number does not hide the label, and unknown cost is not zero."""
    reply = dataclasses.replace(_answered(3.0, "ms", "yes"), usage=None)
    text = format_markdown(_report((_LABEL, reply)))
    assert "| sag | correct | yes | yes | 1 | 4 | not reported |" in text
    assert "prices: not reported" in text


def test_empty_report_is_not_complete() -> None:
    """A run that lost all its items does not pass as complete."""
    assert not _report().complete


def test_write_report_does_not_overwrite(tmp_path: Path) -> None:
    """An earlier report is kept."""
    report = _report((_LABEL, _answered(label="yes")))
    write_report(report, tmp_path)
    with pytest.raises(FileExistsError):
        write_report(report, tmp_path)


def test_question_set_id_rejects_duplicate_ids() -> None:
    """Two questions with one ID could not be told apart in a report."""
    with pytest.raises(ValueError, match="'tau'"):
        question_set_id([_NUMERIC, _NUMERIC])


def test_question_set_id_tracks_wording_and_tolerance_but_not_order() -> None:
    """Any change to what is asked or accepted gives another fingerprint."""
    reworded = dataclasses.replace(_NUMERIC, text="Time constant?")
    looser = dataclasses.replace(_NUMERIC, scale=NumericScale("ms", rel_tol=0.2))
    base = question_set_id([_NUMERIC, _LABEL])
    assert question_set_id([_LABEL, _NUMERIC]) == base
    assert question_set_id([reworded, _LABEL]) != base
    assert question_set_id([looser, _LABEL]) != base
    moved = dataclasses.replace(_NUMERIC, category=Category.COMPARISON)
    assert question_set_id([moved, _LABEL]) != base


def test_report_shows_a_fit_and_its_scenario_changes_the_fingerprint(
    tmp_path: Path,
) -> None:
    """The prompt does not tell two fits apart, so the fingerprint has to."""
    fit = Question(
        "fit",
        Category.MEASUREMENT,
        "Fit it.",
        FitScale(Scenario(CORTICAL_PYRAMIDAL, {"g_h": 6.0})),
        lambda: Reachability.UNREACHABLE,
    )
    other = dataclasses.replace(
        fit, scale=FitScale(Scenario(CORTICAL_PYRAMIDAL, {"g_h": 5.0}))
    )
    assert question_set_id([fit]) != question_set_id([other])

    refusal = Reply(Status.ANSWERED, FitAnswer("", False, None), (), None, 1.0)
    report = _report((fit, refusal))
    assert "| fit | correct | unreachable | unreachable |" in format_markdown(report)
    item = json.loads(write_report(report, tmp_path).read_text())["items"][0]
    assert item["reply"]["answer"]["reachable"] is False


def _fit_item(
    question_id: str, truth: Reachability, reachable: bool, sweeps: int, **changes: Any
) -> ItemResult:
    """Return the scored item of a fit, without measuring a proposal."""
    answer = FitAnswer("", reachable, {"g_h": 0.07} if reachable else None)
    calls = (
        ToolCall("check_targets", {}, ok=True, sweeps=17),
        ToolCall("fit_parameters", {}, ok=True, sweeps=sweeps - 17),
    )
    item = ItemResult(
        question_id=question_id,
        category=Category.TUNING,
        prompt="",
        repeat=0,
        truth=truth,
        unit=None,
        tolerance=None,
        reply=Reply(Status.ANSWERED, answer, calls, None, 1.0),
        verdict=Verdict.CORRECT,
        optimizer=OptimizerRun(True, 20, 300),
    )
    return dataclasses.replace(item, **changes)


def test_markdown_compares_fits_with_the_optimizer() -> None:
    """Only solved attempts enter the medians; wrong claims are counted apart."""
    yes, no = Reachability.REACHABLE, Reachability.UNREACHABLE
    wrong: dict[str, Any] = {"verdict": Verdict.WRONG}
    items = (
        _fit_item("ih", yes, True, 60),
        _fit_item("ih", yes, True, 100),
        _fit_item("ih", yes, False, 20, **wrong),
        _fit_item("kv", yes, True, 90, optimizer=OptimizerRun(False, 200, 500)),
        _fit_item("rest", no, True, 40, optimizer=None, **wrong),
        _fit_item("rest", no, False, 40, optimizer=None),
    )
    text = format_markdown(dataclasses.replace(_report(), items=items))
    assert "unreachable targets: 1/2" in text
    assert "called unreachable: 1/4" in text
    assert "preset: 90; optimizer alone, on the same attempts: 300" in text
    assert "| ih | 2/3 | 80 | 300 |" in text
    assert "| kv | 1/1 | 90 | 500 (not reached) |" in text
    assert "| rest |" not in text.split("| Question |")[0]
