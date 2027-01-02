"""Ask every question, score the replies and assemble the report."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from ._model import FitScale, Question, Reply, Status, Target, Usage, build_task
from ._report import EvalReport, RunMetadata, grade, question_set_id
from ._scoring import check_truth
from ._tuning import OptimizerRun, optimize_alone


def _git(*arguments: str) -> str:
    """Run a git command in the repository of this file.

    Args:
        *arguments: Its arguments.

    Returns:
        Its output, or ``"unknown"`` if it fails.
    """
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _total_usage(first: Usage | None, second: Usage | None) -> Usage | None:
    """Add the usage of two attempts.

    Args:
        first: Usage of one attempt, or ``None`` if it is not known.
        second: Usage of the other.

    Returns:
        The sum of what is known.
    """
    if first is None or second is None:
        return first or second
    costs = [u.cost_usd for u in (first, second) if u.cost_usd is not None]
    return Usage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        cache_read_tokens=first.cache_read_tokens + second.cache_read_tokens,
        cache_write_tokens=first.cache_write_tokens + second.cache_write_tokens,
        cost_usd=sum(costs) if costs else None,
    )


def _ask(target: Target, question: Question) -> Reply:
    """Ask a question, and ask it once more after an infrastructure error.

    Args:
        target: The agent under test.
        question: The question.

    Returns:
        The last reply, with the tool calls, usage and time of both attempts.
    """
    task = build_task(question)
    first = target.ask(task)
    if first.status is not Status.INFRASTRUCTURE_ERROR:
        return first
    second = target.ask(task)
    problems = [f"first attempt: {first.detail}", second.detail]
    return replace(
        second,
        tool_calls=first.tool_calls + second.tool_calls,
        usage=_total_usage(first.usage, second.usage),
        duration_s=first.duration_s + second.duration_s,
        detail="; ".join(problem for problem in problems if problem),
    )


def _optimizer_runs(questions: Sequence[Question]) -> dict[str, OptimizerRun]:
    """Fit every preset with hidden changes by the optimizer alone.

    Args:
        questions: The questions. Those without a changed preset are skipped.

    Returns:
        What to compare the agent's effort with, keyed by question ID.
    """
    scenarios = {
        question.id: question.scale.scenario
        for question in questions
        if isinstance(question.scale, FitScale)
        and question.scale.scenario.conductance_factors
    }
    if not scenarios:
        return {}
    with ProcessPoolExecutor(min(len(scenarios), 4)) as pool:
        runs = pool.map(optimize_alone, scenarios.values())
        return dict(zip(scenarios, runs, strict=True))


def run_evals(
    target: Target, questions: Sequence[Question], repeats: int = 1, jobs: int = 4
) -> EvalReport:
    """Put questions to an agent and score its answers.

    Every truth, and every fit to compare with, is computed before the first
    question is asked, so a question that the current presets have broken costs
    nothing.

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
    optimizer_runs = _optimizer_runs(questions)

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
            # Agents run in their own process groups, so Ctrl-C does not reach them.
            pool.shutdown(wait=False, cancel_futures=True)
            target.cancel()
            raise
    items = tuple(
        grade(question, truth, reply, repeat, optimizer_runs.get(question.id))
        for (question, truth, repeat), reply in zip(attempts, replies, strict=True)
    )
    return EvalReport(metadata, items)
