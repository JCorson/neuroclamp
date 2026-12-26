"""Ask every question, score the replies and assemble the report."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from ._model import Question, Reply, Status, Target, build_prompt
from ._report import EvalReport, RunMetadata, grade, question_set_id
from ._scoring import check_truth


def _git(*arguments: str) -> str:
    """Run a git command in the repository of this file.

    Args:
        *arguments: Its arguments.

    Returns:
        Its output, or ``""`` if it fails.
    """
    return subprocess.run(
        ["git", *arguments],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def _ask(target: Target, question: Question) -> Reply:
    """Ask a question, and ask it once more after an infrastructure error.

    Args:
        target: The agent under test.
        question: The question.

    Returns:
        The last reply.
    """
    prompt = build_prompt(question)
    reply = target.ask(prompt)
    if reply.status is Status.INFRASTRUCTURE_ERROR:
        reply = target.ask(prompt)
    return reply


def run_evals(
    target: Target, questions: Sequence[Question], repeats: int = 1, jobs: int = 4
) -> EvalReport:
    """Put questions to an agent and score its answers.

    Every truth is computed before the first question is asked, so a question
    that the current presets have broken costs nothing.

    Args:
        target: The agent under test.
        questions: The questions to ask.
        repeats: How many times to ask each question.
        jobs: How many questions to ask at the same time.

    Returns:
        The report, with items in the order of the questions.

    Raises:
        ValueError: If a computed truth cannot be used to score its question.
    """
    started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    question_set = question_set_id(questions)
    truths = [question.truth() for question in questions]
    for question, truth in zip(questions, truths, strict=True):
        check_truth(question, truth)

    metadata = RunMetadata(
        started_at=started_at,
        target=target.name,
        model=target.model,
        client=target.client_info(),
        neuroclamp_version=version("neuroclamp"),
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain")),
        question_set=question_set,
        repeats=repeats,
    )
    attempts = [
        (question, truth, repeat)
        for question, truth in zip(questions, truths, strict=True)
        for repeat in range(repeats)
    ]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_ask, target, question) for question, _, _ in attempts]
        try:
            replies = [future.result() for future in futures]
        except BaseException:
            # Interrupting the run must not leave agents working.
            pool.shutdown(wait=False, cancel_futures=True)
            target.cancel()
            raise
    items = tuple(
        grade(question, truth, reply, repeat)
        for (question, truth, repeat), reply in zip(attempts, replies, strict=True)
    )
    return EvalReport(metadata, items)
