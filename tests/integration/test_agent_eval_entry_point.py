"""Tests of the agent eval command, with a stand-in for Claude Code."""

import json
from pathlib import Path

import pytest

from tests._eval_command import EvalCommand

pytest.importorskip("mcp")


@pytest.fixture
def command(tmp_path: Path) -> EvalCommand:
    """The eval command, unable to reach a model."""
    return EvalCommand(tmp_path)


def test_evals_print_and_write_a_report(command: EvalCommand) -> None:
    """A wrong answer lowers the accuracy without failing the run."""
    code, output = command.run()
    assert code == 0, output
    assert "**Accuracy: 1/2 (50%)**" in output
    (path,) = command.output.iterdir()
    assert json.loads(path.read_text())["summary"]["accuracy"] == pytest.approx(0.5)


def test_evals_fail_below_a_set_accuracy(command: EvalCommand) -> None:
    """The optional limit turns a low accuracy into a failure."""
    code, output = command.run("-n0", "--eval-min-accuracy=0.9")
    assert code == 1
    assert "**Accuracy: 1/2 (50%)**" in output


def test_evals_fail_when_questions_could_not_be_asked(command: EvalCommand) -> None:
    """An incomplete run fails, says why, and still writes its report."""
    code, output = command.run("-n0", SERVER="failed")
    assert code == 1
    assert "some questions could not be asked" in output
    assert "none scored" in output
    assert len(command.pids()) == 4
    assert len(list(command.output.iterdir())) == 1


def test_evals_say_why_they_did_not_run(command: EvalCommand) -> None:
    """A run without a login is visibly skipped."""
    code, output = command.run("-n0", LOGGED_OUT="1")
    assert code == 0
    assert "not logged in" in output
    assert not command.pids()


def test_evals_reject_an_unknown_question_before_asking(
    command: EvalCommand,
) -> None:
    """A mistyped question ID costs nothing."""
    code, output = command.run("-n0", "--eval-questions=typo")
    assert code == 1
    assert "unknown question IDs: ['typo']" in output
    assert not command.pids()


def test_collecting_all_tests_does_not_ask_anything(command: EvalCommand) -> None:
    """The evals are skipped when they are not named."""
    process = command.start("tests", "-n0", "-rs", "-k", "test_agent_evals")
    output, _ = process.communicate(timeout=60)
    assert "runs only when tests/agent_evals is named" in output
    assert not command.pids()
