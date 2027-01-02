"""The eval report: per-item results, summary, JSON file and Markdown table."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from neuroclamp.analysis import to_jsonable

from ._model import (
    ANSWER_SCHEMA,
    FIT_ANSWER_SCHEMA,
    SIMULATION_TOOLS,
    Category,
    FitAnswer,
    FitScale,
    NumericScale,
    Question,
    Reachability,
    Reply,
    Status,
    build_prompt,
)
from ._scoring import Verdict, score
from ._tuning import OptimizerRun


@dataclass(frozen=True)
class ItemResult:
    """One scored reply.

    Attributes:
        question_id: The question's identifier.
        category: The question's category.
        prompt: The text that was sent.
        repeat: Index of this attempt when questions are asked several times.
        truth: The correct answer computed for this run.
        unit: Unit of ``truth``, or ``None`` if it is not a number.
        tolerance: Accepted distance from ``truth``, or ``None`` if it is not a
            number.
        reply: The target's reply.
        verdict: The score.
        optimizer: What the optimizer alone achieves, for a preset with hidden
            changes.
    """

    question_id: str
    category: Category
    prompt: str
    repeat: int
    truth: float | str
    unit: str | None
    tolerance: float | None
    reply: Reply
    verdict: Verdict
    optimizer: OptimizerRun | None = None


@dataclass(frozen=True)
class RunMetadata:
    """What is needed to tell whether two reports can be compared.

    Attributes:
        started_at: Start time, ISO 8601 in UTC.
        target: Name of the kind of agent.
        model: Full ID of the model.
        client: Versions and settings reported by the target.
        neuroclamp_version: Installed version of ``neuroclamp``.
        git_commit: Commit of the checkout under test.
        git_dirty: Whether the checkout had uncommitted changes.
        question_set: Fingerprint from :func:`question_set_id`.
        repeats: How many times each question was asked.
    """

    started_at: str
    target: str
    model: str
    client: Mapping[str, str]
    neuroclamp_version: str
    git_commit: str
    git_dirty: bool
    question_set: str
    repeats: int


@dataclass(frozen=True)
class Tally:
    """Correct answers out of the scored ones.

    Attributes:
        correct: Number of correct answers.
        scored: Number of answers that were scored.
    """

    correct: int
    scored: int

    @property
    def accuracy(self) -> float | None:
        """Fraction correct, or ``None`` if nothing was scored."""
        return self.correct / self.scored if self.scored else None


@dataclass(frozen=True)
class Effort:
    """Work done to answer one or more questions.

    Attributes:
        simulations: Successful simulation tool calls.
        sweeps: Sweeps those simulations ran.
        tool_calls: All ``neuroclamp`` tool calls.
        failed_tool_calls: Tool calls that returned an error.
        input_tokens: Input tokens, including those read from and written to
            the prompt cache, or ``None`` if no reply reports usage.
        output_tokens: Generated tokens, or ``None`` if no reply reports usage.
        cost_usd: Cost at API prices, over the replies that report it, or
            ``None`` if none does.
        duration_s: Summed wall-clock time in seconds.
    """

    simulations: int
    sweeps: int
    tool_calls: int
    failed_tool_calls: int
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    duration_s: float


@dataclass(frozen=True)
class EvalReport:
    """The results of one eval run.

    Attributes:
        metadata: What was run, and how.
        items: One result for each question and repeat.
    """

    metadata: RunMetadata
    items: tuple[ItemResult, ...]

    @property
    def complete(self) -> bool:
        """Whether there are items and all could be put to the agent."""
        return bool(self.items) and self.overall.scored == len(self.items)

    @property
    def overall(self) -> Tally:
        """Score over all items."""
        return _tally(self.items)

    @property
    def by_category(self) -> dict[Category, Tally]:
        """Score for each category that has items."""
        present = {item.category for item in self.items}
        return {
            category: _tally(i for i in self.items if i.category is category)
            for category in Category
            if category in present
        }


def _tally(items: Iterable[ItemResult]) -> Tally:
    """Count correct and scored items.

    Args:
        items: The items to count.

    Returns:
        The tally.
    """
    scored = [i.verdict for i in items if i.verdict is not Verdict.NOT_SCORED]
    return Tally(correct=scored.count(Verdict.CORRECT), scored=len(scored))


def effort(replies: Iterable[Reply]) -> Effort:
    """Add up the work behind some replies.

    Args:
        replies: The replies.

    Returns:
        The totals.
    """
    replies = list(replies)
    calls = [call for reply in replies for call in reply.tool_calls]
    simulations = [c for c in calls if c.ok and c.name in SIMULATION_TOOLS]
    usages = [reply.usage for reply in replies if reply.usage is not None]
    costs = [u.cost_usd for u in usages if u.cost_usd is not None]
    return Effort(
        simulations=len(simulations),
        sweeps=sum(call.sweeps or 0 for call in simulations),
        tool_calls=len(calls),
        failed_tool_calls=sum(not call.ok for call in calls),
        input_tokens=sum(
            u.input_tokens + u.cache_read_tokens + u.cache_write_tokens for u in usages
        )
        if usages
        else None,
        output_tokens=sum(u.output_tokens for u in usages) if usages else None,
        cost_usd=sum(costs) if costs else None,
        duration_s=sum(reply.duration_s for reply in replies),
    )


def grade(
    question: Question,
    truth: float | str,
    reply: Reply,
    repeat: int = 0,
    optimizer: OptimizerRun | None = None,
) -> ItemResult:
    """Score a reply and record it with its question.

    Args:
        question: The question that was asked.
        truth: Its correct answer.
        reply: The target's reply.
        repeat: Index of this attempt.
        optimizer: What the optimizer alone achieves, if that was measured.

    Returns:
        The item for the report.
    """
    unit = tolerance = None
    if isinstance(question.scale, NumericScale) and not isinstance(truth, str):
        unit = question.scale.unit
        tolerance = question.scale.tolerance(truth)
    return ItemResult(
        question_id=question.id,
        category=question.category,
        prompt=build_prompt(question),
        repeat=repeat,
        truth=truth,
        unit=unit,
        tolerance=tolerance,
        reply=reply,
        verdict=score(question, truth, reply),
        optimizer=optimizer,
    )


def question_set_id(questions: Iterable[Question]) -> str:
    """Return a fingerprint of what is asked and how it is scored.

    Reports with different fingerprints are not directly comparable. The true
    values are not part of it, because they follow the presets; each report
    stores them item by item.

    Args:
        questions: The questions, in any order.

    Returns:
        Twelve hexadecimal digits.

    Raises:
        ValueError: If two questions have the same ID.
    """
    entries: dict[str, object] = {}
    for question in questions:
        if question.id in entries:
            raise ValueError(f"two questions have the ID {question.id!r}")
        scale = asdict(question.scale)
        entry: list[object] = [question.category, build_prompt(question), scale]
        if isinstance(question.scale, FitScale):
            entry.append(FIT_ANSWER_SCHEMA)
        entries[question.id] = entry
    content = json.dumps([ANSWER_SCHEMA, entries], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def write_report(report: EvalReport, directory: Path) -> Path:
    """Write a report as JSON.

    Args:
        report: The report.
        directory: Directory for the file, created if needed.

    Returns:
        Path of the new file, named after the start time, target and model.

    Raises:
        FileExistsError: If that file exists.
    """
    metadata = report.metadata
    name = "-".join((metadata.started_at, metadata.target, metadata.model))
    path = directory / f"{re.sub(r'[^A-Za-z0-9.-]+', '', name)}.json"
    content = {
        "metadata": metadata,
        "summary": {
            "complete": report.complete,
            "accuracy": report.overall.accuracy,
            "overall": report.overall,
            "by_category": report.by_category,
            "effort": effort(item.reply for item in report.items),
        },
        "items": report.items,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(to_jsonable(content), file, ensure_ascii=False, indent=2)
        file.write("\n")
    return path


def _format_tally(tally: Tally) -> str:
    """Format a score.

    Args:
        tally: The score.

    Returns:
        Text such as ``"3/4 (75%)"``.
    """
    if tally.accuracy is None:
        return "none scored"
    return f"{tally.correct}/{tally.scored} ({tally.accuracy:.0%})"


def _format_truth(item: ItemResult) -> str:
    """Format the correct answer of an item.

    Args:
        item: The item.

    Returns:
        The label, or the value with its tolerance and unit.
    """
    if isinstance(item.truth, str) or item.tolerance is None:
        return str(item.truth)
    return f"{item.truth:.4g} ± {item.tolerance:.2g} {item.unit}".rstrip()


def _format_answer(item: ItemResult) -> str:
    """Format the part of the structured answer that is scored.

    Args:
        item: The item.

    Returns:
        The label, value or conductances, or the status if the agent did not answer.
    """
    answer = item.reply.answer
    if item.reply.status is not Status.ANSWERED:
        return str(item.reply.status)
    if answer is None:
        return "empty"
    if isinstance(answer, FitAnswer):
        if not answer.reachable:
            return str(Reachability.UNREACHABLE)
        proposed = (answer.conductances or {}).items()
        return ", ".join(f"{k} = {v:.4g}" for k, v in proposed) or "empty"
    if item.unit is None:
        return answer.label or "empty"
    if answer.value is None:
        return "empty"
    return f"{answer.value:.4g} {answer.units or ''}".rstrip()


def _format_usage(work: Effort) -> str:
    """Format token counts.

    Args:
        work: The effort to describe.

    Returns:
        Text such as ``"1,400 in, 20 out"``.
    """
    if work.input_tokens is None or work.output_tokens is None:
        return "not reported"
    return f"{work.input_tokens:,} in, {work.output_tokens:,} out"


def _one_line(text: str) -> str:
    """Collapse the whitespace in a text so that it fits one Markdown line.

    Args:
        text: The text.

    Returns:
        The text without newlines.
    """
    return re.sub(r"\s+", " ", text)


def _format_claims(items: Iterable[ItemResult], truth: Reachability) -> str:
    """Count the answers that are wrong about whether targets can be reached.

    Args:
        items: The items of the report.
        truth: Count over the questions with this truth.

    Returns:
        Text such as ``"1/9"``, over the answers that make a claim.
    """
    claims = [
        item.reply.answer.reachable
        for item in items
        if item.truth == truth and isinstance(item.reply.answer, FitAnswer)
    ]
    wrong = claims.count(truth is not Reachability.REACHABLE)
    return f"{wrong}/{len(claims)}"


def _format_tuning(items: Iterable[ItemResult]) -> list[str]:
    """Compare the agent's fits with those of the optimizer alone.

    The agent's sweeps include all its checks, and the medians are over the attempts
    that solved the question: an attempt that gives up early is not cheap.

    Args:
        items: The items of the report.

    Returns:
        Markdown lines, none if the report has no fits.
    """
    items = [item for item in items if isinstance(item.truth, Reachability)]
    if not items:
        return []
    lines = [
        "",
        f"- Fits forced on unreachable targets: "
        f"{_format_claims(items, Reachability.UNREACHABLE)}",
        f"- Reachable targets called unreachable: "
        f"{_format_claims(items, Reachability.REACHABLE)}",
    ]
    compared: dict[str, list[ItemResult]] = {}
    for item in items:
        if item.optimizer is not None and item.verdict is not Verdict.NOT_SCORED:
            compared.setdefault(item.question_id, []).append(item)
    if not compared:
        return lines
    rows = []
    agent_sweeps: list[int] = []
    optimizer_sweeps: list[int] = []
    for question_id, attempts in compared.items():
        solved = [i for i in attempts if i.verdict is Verdict.CORRECT]
        sweeps = [effort([item.reply]).sweeps for item in solved]
        alone = attempts[0].optimizer
        assert alone is not None
        agent_sweeps += sweeps
        optimizer_sweeps += [alone.sweeps] * len(solved)
        cells = (
            question_id,
            f"{len(solved)}/{len(attempts)}",
            f"{median(sweeps):g}" if sweeps else "-",
            f"{alone.sweeps}" + ("" if alone.reached else " (not reached)"),
        )
        rows.append(f"| {' | '.join(cells)} |")
    if agent_sweeps:
        lines.append(
            f"- Median sweeps to solve an altered preset: {median(agent_sweeps):g}; "
            f"optimizer alone, on the same attempts: {median(optimizer_sweeps):g}"
        )
    return [
        *lines,
        "",
        "| Altered preset | Solved | Median sweeps | Optimizer alone |",
        "|---|---|---|---|",
        *rows,
    ]


def format_markdown(report: EvalReport) -> str:
    """Format a report for a pull request or a terminal.

    Args:
        report: The report.

    Returns:
        A summary and one table row for each item.
    """
    metadata = report.metadata
    total = effort(item.reply for item in report.items)
    not_scored = len(report.items) - report.overall.scored
    commit = metadata.git_commit[:7] + (" (modified)" if metadata.git_dirty else "")
    categories = ", ".join(
        f"{category} {_format_tally(tally)}"
        for category, tally in report.by_category.items()
    )
    lines = [
        f"**Accuracy: {_format_tally(report.overall)}**"
        + (f", {not_scored} not scored" if not_scored else ""),
        "",
        f"- By category: {categories}",
        f"- Target: {metadata.target}, {metadata.model}",
        *(f"- {name}: {_one_line(value)}" for name, value in metadata.client.items()),
        f"- neuroclamp {metadata.neuroclamp_version} at {commit}, "
        f"question set {metadata.question_set}, {metadata.started_at}",
        f"- Simulations: {total.simulations} ({total.sweeps} sweeps); tool calls: "
        f"{total.tool_calls} ({total.failed_tool_calls} failed)",
        f"- Tokens, cached input included: {_format_usage(total)}; cost at API "
        "prices: "
        + ("not reported" if total.cost_usd is None else f"${total.cost_usd:.2f}"),
        *_format_tuning(report.items),
        "",
        "| Question | Verdict | Answer | Truth | Simulations | Tool calls | Tokens |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in report.items:
        work = effort([item.reply])
        cells = (
            item.question_id + (f" #{item.repeat + 1}" if item.repeat else ""),
            str(item.verdict),
            _format_answer(item),
            _format_truth(item),
            str(work.simulations),
            str(work.tool_calls),
            _format_usage(work),
        )
        escaped = (_one_line(cell).replace("|", r"\|") for cell in cells)
        lines.append(f"| {' | '.join(escaped)} |")
    return "\n".join(lines) + "\n"
