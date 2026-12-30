"""Records shared by the agent evals: questions, replies and the target interface.

A :class:`Question` carries its prompt, how its answer is scored, and a
function that computes the correct answer with ``neuroclamp``. A
:class:`Target` is an agent under test. It receives the text from
:func:`build_prompt` and gives a :class:`Reply`, so every agent is asked the
same thing and scored the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

#: Agent tools that run a simulation. The other tools analyze a stored run or
#: describe presets.
SIMULATION_TOOLS = frozenset(
    {"check_targets", "fit_parameters", "run_current_clamp", "run_voltage_clamp"}
)


class Category(StrEnum):
    """What a question mainly tests."""

    MEASUREMENT = "measurement"
    PHENOTYPE = "phenotype"
    COMPARISON = "comparison"
    PROTOCOL_CHOICE = "protocol_choice"


@dataclass(frozen=True)
class NumericScale:
    """Scoring of an answer that is a number.

    Attributes:
        unit: Unit in which the question asks for the value and the truth is
            computed, or ``""`` for a dimensionless ratio.
        abs_tol: Accepted distance from the truth, in ``unit``.
        rel_tol: Accepted distance as a fraction of the truth. The larger of
            the two tolerances applies.

    Raises:
        ValueError: If a tolerance is negative or both are zero.
    """

    unit: str
    abs_tol: float = 0.0
    rel_tol: float = 0.0

    def __post_init__(self) -> None:
        """Reject a scale that no measured value could satisfy."""
        if min(self.abs_tol, self.rel_tol) < 0 or not (self.abs_tol or self.rel_tol):
            raise ValueError("a numeric scale needs a positive tolerance")

    def tolerance(self, truth: float) -> float:
        """Return the accepted distance from a true value.

        Args:
            truth: The true value, in ``unit``.

        Returns:
            The tolerance, in ``unit``.
        """
        return max(self.abs_tol, self.rel_tol * abs(truth))


@dataclass(frozen=True)
class LabelScale:
    """Scoring of an answer that is one of a fixed set of labels.

    Attributes:
        labels: The labels the question offers.
    """

    labels: tuple[str, ...]


@dataclass(frozen=True)
class Question:
    """One eval item.

    Attributes:
        id: Short unique identifier.
        category: What the question mainly tests.
        text: The question, with every condition that its answer depends on.
        scale: How the answer is scored.
        truth: Computes the correct answer from the current presets: a number
            in the scale's unit, or one of its labels.
    """

    id: str
    category: Category
    text: str
    scale: NumericScale | LabelScale
    truth: Callable[[], float | str]


@dataclass(frozen=True)
class Answer:
    """An agent's structured final answer.

    Attributes:
        prose: The answer in words, kept for auditing and never scored.
        value: The numeric answer, or ``None`` when a label was asked for.
        units: Units of ``value``.
        label: The chosen label, or ``None`` when a number was asked for.
    """

    prose: str
    value: float | None
    units: str | None
    label: str | None


@dataclass(frozen=True)
class ToolCall:
    """One call the agent made to a ``neuroclamp`` tool.

    Attributes:
        name: Tool name, without any prefix the client adds.
        arguments: The arguments the agent passed.
        ok: Whether the tool returned a result rather than an error.
        sweeps: Number of sweeps simulated, or ``None`` if the call did not
            run a simulation.
    """

    name: str
    arguments: Mapping[str, Any]
    ok: bool
    sweeps: int | None = None


@dataclass(frozen=True)
class Usage:
    """Model usage for one question.

    Attributes:
        input_tokens: Input tokens that were neither read from nor written to
            the prompt cache.
        output_tokens: Generated tokens.
        cache_read_tokens: Input tokens read from the prompt cache.
        cache_write_tokens: Input tokens written to the prompt cache.
        cost_usd: Cost at API prices, or ``None`` if the target does not
            report it.
    """

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float | None = None


class Status(StrEnum):
    """How an attempt to answer a question ended."""

    ANSWERED = "answered"
    NO_ANSWER = "no_answer"
    BUDGET_EXHAUSTED = "budget_exhausted"
    #: The agent never had a fair chance, for example because the client could
    #: not log in or the tools were not available.
    INFRASTRUCTURE_ERROR = "infrastructure_error"


@dataclass(frozen=True)
class Reply:
    """Everything a target reports about one question.

    Attributes:
        status: How the attempt ended.
        answer: The structured answer, present when ``status`` is
            ``ANSWERED``.
        tool_calls: The ``neuroclamp`` tool calls, in order.
        usage: Model usage, or ``None`` if it is not known.
        duration_s: Wall-clock time in seconds.
        detail: What went wrong, or ``""``.
    """

    status: Status
    answer: Answer | None
    tool_calls: tuple[ToolCall, ...]
    usage: Usage | None
    duration_s: float
    detail: str = ""


class Target(Protocol):
    """An agent under test."""

    @property
    def name(self) -> str:
        """Short name of the kind of agent, such as ``"claude-code"``."""
        ...

    @property
    def model(self) -> str:
        """Full ID of the model that answers."""
        ...

    def client_info(self) -> Mapping[str, str]:
        """Return versions and settings that may affect results.

        Returns:
            Values to store with the report, keyed by name.
        """
        ...

    def ask(self, prompt: str) -> Reply:
        """Answer one question, starting from a clean state.

        Implementations are called from several threads at once. They report
        failures through ``Reply.status`` rather than raise.

        Args:
            prompt: Text from :func:`build_prompt`.

        Returns:
            The reply.
        """
        ...

    def cancel(self) -> None:
        """Stop the questions being answered and refuse new ones."""
        ...


#: JSON schema of the structured answer that every target asks the model for.
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "prose": {
            "type": "string",
            "description": "The answer in one to three sentences, with the "
            "protocol and measurements that support it.",
        },
        "value": {
            "type": ["number", "null"],
            "description": "The numeric answer, or null if a label is asked for.",
        },
        "units": {
            "type": ["string", "null"],
            "description": "Unit of value, or null if it has none.",
        },
        "label": {
            "type": ["string", "null"],
            "description": "The chosen label, or null if a number is asked for.",
        },
    },
    "required": ["prose", "value", "units", "label"],
    "additionalProperties": False,
}


def build_prompt(question: Question) -> str:
    """Return the full text that a target sends to the model.

    Args:
        question: The question to ask.

    Returns:
        The question followed by the form its answer must take.
    """
    if isinstance(question.scale, LabelScale):
        labels = ", ".join(question.scale.labels)
        form = f"Give the answer as `label`, exactly one of: {labels}."
    elif question.scale.unit:
        form = f'Give the answer as `value` with `units` "{question.scale.unit}".'
    else:
        form = "Give the answer as `value`, a dimensionless number, with `units` null."
    return (
        f"{question.text}\n\n"
        "Answer for the simulated neuron preset by running experiments with the "
        "neuroclamp tools, not from the literature. Use preset parameters except "
        f"where the question changes them.\n{form}"
    )
