"""Tests for the agent eval runner, with a stand-in for the agent."""

import math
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
    Task,
    ToolCall,
    Usage,
)
from tests.agent_evals._runner import run_evals
from tests.agent_evals._scoring import Verdict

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

    def ask(self, task: Task) -> Reply:
        """Answer "yes", fail or raise."""
        with self._lock:
            self.asked[task.prompt] += 1
            attempt = self.asked[task.prompt]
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
    agent = _FakeAgent()
    questions = [_question("a"), _question("b", "no"), _question("c")]
    report = run_evals(agent, questions, repeats=2, jobs=3)
    assert [(i.question_id, i.repeat) for i in report.items] == [
        (question_id, repeat) for question_id in "abc" for repeat in (0, 1)
    ]
    assert report.complete
    assert report.overall.accuracy == pytest.approx(2 / 3)
    assert set(agent.asked.values()) == {2}, "a wrong answer is not retried"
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
    """One failure is retried and its cost kept; a second one is final."""
    agent = _FakeAgent(failures=failures)
    report = run_evals(agent, [_question("a")])
    assert agent.asked.total() == asked
    assert report.items[0].verdict is verdict
    usage = report.items[0].reply.usage
    assert (usage.cost_usd if usage else 0) == pytest.approx(0.5 * failures)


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
