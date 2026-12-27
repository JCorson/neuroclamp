"""Tests for the agent eval runner, with a stand-in for the agent."""

import argparse
import math
import signal
import threading
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest

from tests.agent_evals._model import (
    Answer,
    Category,
    LabelScale,
    Question,
    Reply,
    Status,
    Target,
    ToolCall,
    Usage,
)
from tests.agent_evals._runner import _interrupt_when_terminated, run_evals
from tests.agent_evals._scoring import Verdict
from tests.agent_evals.conftest import _fraction, _is_eval_path, _positive_int

_FAILED = Reply(
    Status.INFRASTRUCTURE_ERROR,
    None,
    (ToolCall("list_presets", {}, ok=True),),
    Usage(10, 1, 0, 0, cost_usd=0.5),
    2.0,
    "offline",
)


@dataclass
class _FakeAgent:
    """An agent that answers "yes", after a set number of failures.

    Attributes:
        failures: Infrastructure errors to give for each prompt first.
        error: An exception to raise instead of answering.
    """

    failures: int = 0
    error: BaseException | None = None
    asked: Counter[str] = field(default_factory=Counter)
    canceled: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def name(self) -> str:
        """Short name of this kind of agent."""
        return "fake"

    @property
    def model(self) -> str:
        """Full ID of the model."""
        return "fake-1"

    def client_info(self) -> Mapping[str, str]:
        """Return settings for the report."""
        return {"Client": "1.0"}

    def ask(self, prompt: str) -> Reply:
        """Answer "yes", fail or raise."""
        with self._lock:
            self.asked[prompt] += 1
            attempt = self.asked[prompt]
        if self.error is not None:
            raise self.error
        if attempt <= self.failures:
            return _FAILED
        return Reply(Status.ANSWERED, Answer("", None, None, "yes"), (), None, 1.0)

    def cancel(self) -> None:
        """Record that the run was canceled."""
        self.canceled = True


def _question(question_id: str, truth: str = "yes") -> Question:
    """Return a yes/no question."""
    scale = LabelScale(("yes", "no"))
    return Question(
        question_id, Category.PHENOTYPE, f"{question_id}?", scale, lambda: truth
    )


def test_run_evals_scores_every_question_in_order() -> None:
    """Each repeat of each question gives one item, with the run's metadata."""
    agent: Target = _FakeAgent()
    questions = [_question("a"), _question("b", "no"), _question("c")]
    report = run_evals(agent, questions, repeats=2, jobs=3)
    assert [(i.question_id, i.repeat) for i in report.items] == [
        (question_id, repeat) for question_id in "abc" for repeat in (0, 1)
    ]
    assert report.complete
    assert report.overall.accuracy == pytest.approx(2 / 3)
    metadata = report.metadata
    assert (metadata.target, metadata.model) == ("fake", "fake-1")
    assert metadata.client == {"Client": "1.0"}
    assert metadata.repeats == 2
    assert metadata.started_at.endswith("Z")


@pytest.mark.parametrize(
    ("failures", "asked", "verdict"),
    [(0, 1, Verdict.CORRECT), (1, 2, Verdict.CORRECT), (2, 2, Verdict.NOT_SCORED)],
)
def test_run_evals_retries_an_infrastructure_error_once(
    failures: int, asked: int, verdict: Verdict
) -> None:
    """One failure is retried; a second makes the run incomplete."""
    agent = _FakeAgent(failures=failures)
    report = run_evals(agent, [_question("a")])
    assert agent.asked.total() == asked
    assert report.items[0].verdict is verdict


def test_run_evals_keeps_the_cost_of_a_failed_attempt() -> None:
    """The report shows a retry and what the first attempt used."""
    reply = run_evals(_FakeAgent(failures=1), [_question("a")]).items[0].reply
    assert reply.status is Status.ANSWERED
    assert reply.usage == _FAILED.usage
    assert reply.tool_calls == _FAILED.tool_calls
    assert reply.duration_s == pytest.approx(3.0)
    assert reply.detail == "first attempt: offline"

    reply = run_evals(_FakeAgent(failures=2), [_question("a")]).items[0].reply
    assert reply.usage == Usage(20, 2, 0, 0, cost_usd=1.0)
    assert reply.detail == "first attempt: offline; offline"


def test_run_evals_does_not_retry_a_wrong_answer() -> None:
    """A wrong answer is the result, not a failure to retry."""
    agent = _FakeAgent()
    report = run_evals(agent, [_question("a", "no")])
    assert agent.asked.total() == 1
    assert report.items[0].verdict is Verdict.WRONG


def test_run_evals_asks_nothing_when_a_truth_is_broken() -> None:
    """A question that the presets have broken stops the run before it costs."""
    agent = _FakeAgent()
    with pytest.raises(ValueError, match="'b' has unusable truth"):
        run_evals(agent, [_question("a"), _question("b", str(math.nan))])
    assert not agent.asked


def test_run_evals_cancels_the_agent_when_interrupted() -> None:
    """An interrupted run does not leave the agent working."""
    agent = _FakeAgent(error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_evals(agent, [_question("a"), _question("b")])
    assert agent.canceled


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("tests/agent_evals", True),
        ("tests/agent_evals/", True),
        ("tests/agent_evals/test_agent_evals.py::test_agent_evals", True),
        ("tests", False),
        ("tests/unit", False),
        (".", False),
    ],
)
def test_evals_run_only_when_named(
    argument: str, expected: bool, pytestconfig: pytest.Config
) -> None:
    """Collecting all tests does not start a paid run."""
    assert _is_eval_path(argument, pytestconfig.rootpath) is expected


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="needs SIGHUP")
def test_termination_interrupts_once_and_handlers_are_restored() -> None:
    """Repeated signals do not cut the cleanup short; ignored ones stay ignored."""
    terminate = signal.getsignal(signal.SIGTERM)
    hang_up = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with pytest.raises(KeyboardInterrupt), _interrupt_when_terminated():
            signal.raise_signal(signal.SIGHUP)
            try:
                signal.raise_signal(signal.SIGTERM)
            finally:
                signal.raise_signal(signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) is terminate
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, hang_up)


def test_option_ranges() -> None:
    """Values that would waste a run are rejected when options are read."""
    assert _positive_int("3") == 3
    assert _fraction("0.9") == pytest.approx(0.9)
    for text in ("0", "-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            _positive_int(text)
    for text in ("90", "-0.1", "nan"):
        with pytest.raises(argparse.ArgumentTypeError):
            _fraction(text)
