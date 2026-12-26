"""Run the agent evals and write a report.

This calls a language model. It runs only when ``tests/agent_evals`` is named
on the command line::

    uv run --frozen -m pytest tests/agent_evals
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from ._claude_code import ClaudeCodeTarget
from ._questions import QUESTIONS
from ._report import format_markdown, write_report
from ._runner import run_evals
from ._scoring import Verdict
from .conftest import REPORT_PROPERTY

_RESULTS = Path(__file__).parent / "results"


def test_agent_evals(
    pytestconfig: pytest.Config,
    named_on_command_line: bool,
    record_property: Callable[[str, object], None],
) -> None:
    """Every question can be asked, and the accuracy reaches any set minimum.

    Wrong answers lower the reported accuracy but fail the test only with
    ``--eval-min-accuracy``, because a model's answers vary between runs. All
    questions are in one test, so that they share one report and are asked at
    the same time.
    """
    if not named_on_command_line:
        pytest.skip("runs only when tests/agent_evals is named on the command line")
    targets = {"claude-code": ClaudeCodeTarget}
    target_name = pytestconfig.getoption("--eval-target")
    assert target_name in targets, f"--eval-target must be one of {sorted(targets)}"
    target = targets[target_name](model=pytestconfig.getoption("--eval-model"))
    if reason := target.unavailable_reason():
        pytest.skip(reason)

    selected = [i for i in pytestconfig.getoption("--eval-questions").split(",") if i]
    unknown = set(selected) - {question.id for question in QUESTIONS}
    assert not unknown, f"unknown question IDs: {sorted(unknown)}"
    report = run_evals(
        target,
        [q for q in QUESTIONS if not selected or q.id in selected],
        repeats=pytestconfig.getoption("--eval-repeats"),
        jobs=pytestconfig.getoption("--eval-jobs"),
    )
    path = write_report(report, _RESULTS)
    record_property(REPORT_PROPERTY, f"{format_markdown(report)}\nWritten to {path}")

    failures = [
        f"{item.question_id}: {item.reply.detail}"
        for item in report.items
        if item.verdict is Verdict.NOT_SCORED
    ]
    assert report.complete, "some questions could not be asked:\n" + "\n".join(failures)
    minimum = pytestconfig.getoption("--eval-min-accuracy")
    if minimum is not None:
        accuracy = report.overall.accuracy
        assert accuracy is not None and accuracy >= minimum
