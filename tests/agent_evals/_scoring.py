"""Mechanical scoring of an agent's structured answer against ground truth."""

from __future__ import annotations

import math
import re
import unicodedata
from enum import StrEnum

from ._model import (
    Answer,
    FitAnswer,
    FitScale,
    LabelScale,
    Question,
    Reachability,
    Reply,
    Status,
)


class Verdict(StrEnum):
    """Outcome of scoring one reply."""

    CORRECT = "correct"
    WRONG = "wrong"
    WRONG_UNITS = "wrong_units"
    NO_ANSWER = "no_answer"
    #: The question could not be put to the agent; left out of the accuracy.
    NOT_SCORED = "not_scored"


#: Normalized unit symbol to its dimension and its size in the dimension's
#: base unit.
_UNITS: dict[str, tuple[str, float]] = {
    "": ("ratio", 1.0),
    "%": ("ratio", 1e-2),
    "V": ("voltage", 1e3),
    "mV": ("voltage", 1.0),
    "mv": ("voltage", 1.0),
    "μV": ("voltage", 1e-3),
    "s": ("time", 1e3),
    "ms": ("time", 1.0),
    "μs": ("time", 1e-3),
    "Hz": ("frequency", 1.0),
    "hz": ("frequency", 1.0),
    "kHz": ("frequency", 1e3),
    "/s": ("frequency", 1.0),
    "mA/cm2": ("current density", 1e3),
    "μA/cm2": ("current density", 1.0),
    "nA/cm2": ("current density", 1e-3),
    "Ωcm2": ("specific resistance", 1e-3),
    "kΩcm2": ("specific resistance", 1.0),
    "MΩcm2": ("specific resistance", 1e3),
}

#: Ways to say that a value has no unit.
_NO_UNIT_WORDS = frozenset(
    "1 dimensionless fold fraction n/a none null ratio unitless x ×".split()
)

_PREFIXES = {
    "nano": "n",
    "micro": "μ",
    "milli": "m",
    "kil": "k",
    "kilo": "k",
    "meg": "M",
    "mega": "M",
}
_UNIT_WORDS = {"volt": "V", "sec": "s", "amp": "A", "ohm": "Ω", "hertz": "Hz"}
_SPELLED_OUT = re.compile(
    r"(nano|micro|milli|kilo?|mega?)?[ -]?"
    r"(volt|sec(?=ond)|sec|amp(?=ere)|amp|ohm|hertz)(?:ond|ere)?s?",
    re.IGNORECASE,
)


def _spelled_out_symbol(match: re.Match[str]) -> str:
    """Return the symbol for a unit name.

    Args:
        match: A match of ``_SPELLED_OUT``.

    Returns:
        The symbol, such as ``"kΩ"`` for ``"kilohms"``.
    """
    prefix, name = match.groups()
    symbol = _UNIT_WORDS[name.casefold()]
    return _PREFIXES[prefix.casefold()] + symbol if prefix else symbol


def _normalize_unit(unit: str) -> str:
    """Rewrite a unit in the spelling that ``_UNITS`` uses.

    Names of units are read in any case. The case of symbols is kept, because
    it separates milli from mega and seconds from siemens.

    Args:
        unit: A unit in any common spelling, including names and LaTeX.

    Returns:
        The symbol with one spelling of µ, Ω, exponents, products and
        quotients.
    """
    symbol = unicodedata.normalize("NFKC", unit)
    symbol = symbol.translate(
        str.maketrans(
            {
                "\N{MINUS SIGN}": "-",
                "\N{DIVISION SLASH}": "/",
                "\N{FRACTION SLASH}": "/",
            }
        )
    )
    words = re.findall(r"[^\s()]+", symbol.casefold())
    if all(word in _NO_UNIT_WORDS for word in words):
        return ""

    symbol = re.sub(r"\\(cdot|times|mathrm|text|,)", " ", symbol)
    symbol = symbol.replace("\\mu", "μ").replace("\\Omega", "Ω")
    symbol = re.sub(r"\bpercent\b", "%", symbol, flags=re.IGNORECASE)
    symbol = re.sub(
        r"\b(square centimeters?|centimeters? squared|square cm)\b",
        "cm2",
        symbol,
        flags=re.IGNORECASE,
    )
    symbol = re.sub(r"\bper\b", "/", symbol, flags=re.IGNORECASE)
    symbol = _SPELLED_OUT.sub(_spelled_out_symbol, symbol)
    # Products and grouping carry no information here; a hyphen is a product
    # unless it starts a negative exponent.
    symbol = re.sub(r"[\s·⋅∙•×*.^${}()\\]", "", symbol)
    symbol = re.sub(r"-(?!\d)", "", symbol)
    symbol = re.sub(r"^u(?=[AVs])", "μ", symbol)
    symbol = re.sub(r"^K(?=Ω)", "k", symbol)
    symbol = re.sub(r"/?cm-2$", "/cm2", symbol)
    return re.sub(r"^(spikes?|APs?|actionpotentials?|1)?(/s|(?<!m)s-1)$", "/s", symbol)


def convert(value: float, unit: str | None, to: str) -> float | None:
    """Convert a value between units of the same dimension.

    Args:
        value: The value to convert.
        unit: Its unit in any common spelling; ``None`` means no unit.
        to: The unit to convert to.

    Returns:
        The converted value, or ``None`` if ``unit`` is unknown or measures
        something else.

    Raises:
        ValueError: If ``to`` is not a known unit.
    """
    target = _UNITS.get(_normalize_unit(to))
    if target is None:
        raise ValueError(f"unknown unit {to!r}")
    source = _UNITS.get(_normalize_unit(unit or ""))
    if source is None or source[0] != target[0]:
        return None
    return value * source[1] / target[1]


def _normalize_label(label: str) -> str:
    """Return a label without case, word separators or surrounding quotes.

    Args:
        label: A label.

    Returns:
        The normalized label.
    """
    return re.sub(r"[\s_-]+", "_", label.strip(" \t\n\"'`*.")).casefold()


def check_truth(question: Question, truth: float | str) -> None:
    """Raise if a computed truth cannot be used to score its question.

    A truth can become unusable when a preset changes, for example when a
    measurement is no longer defined. That is a fault of the question and must
    not count against the agent.

    Args:
        question: The question.
        truth: Its computed answer.

    Raises:
        ValueError: If ``truth`` is not a finite number for a numeric
            question, not one of the labels of a label question, or not a
            :class:`Reachability` for a fit.
    """
    if isinstance(question.scale, FitScale):
        usable = isinstance(truth, Reachability)
    elif isinstance(question.scale, LabelScale):
        usable = truth in question.scale.labels
    else:
        usable = isinstance(truth, (int, float)) and math.isfinite(truth)
    if not usable:
        raise ValueError(f"question {question.id!r} has unusable truth {truth!r}")


def _score_fit(scale: FitScale, truth: float | str, answer: FitAnswer) -> Verdict:
    """Score proposed conductances, or the claim that there are none.

    Args:
        scale: The question's scale.
        truth: Whether the targets can be reached.
        answer: The agent's answer.

    Returns:
        The verdict. A proposal is correct if the neuron with these conductances is
        within every range when measured again, whatever the agent reported.
    """
    if not answer.reachable:
        correct = truth == Reachability.UNREACHABLE
    elif not answer.conductances:
        return Verdict.NO_ANSWER
    else:
        correct = scale.scenario.reached_by(answer.conductances)
    return Verdict.CORRECT if correct else Verdict.WRONG


def score(question: Question, truth: float | str, reply: Reply) -> Verdict:
    """Score a reply.

    Only the structured answer counts; the prose is never searched for one.

    Args:
        question: The question that was asked.
        truth: Its correct answer, from ``question.truth()``.
        reply: The target's reply.

    Returns:
        The verdict.

    Raises:
        ValueError: If ``truth`` cannot be used to score the question.
    """
    check_truth(question, truth)
    if reply.status is Status.INFRASTRUCTURE_ERROR:
        return Verdict.NOT_SCORED
    answer = reply.answer
    if reply.status is not Status.ANSWERED or answer is None:
        return Verdict.NO_ANSWER

    if isinstance(question.scale, FitScale):
        if not isinstance(answer, FitAnswer):
            return Verdict.NO_ANSWER
        return _score_fit(question.scale, truth, answer)
    if not isinstance(answer, Answer):
        return Verdict.NO_ANSWER

    if isinstance(question.scale, LabelScale):
        if answer.label is None:
            return Verdict.NO_ANSWER
        matches = _normalize_label(answer.label) == _normalize_label(str(truth))
        return Verdict.CORRECT if matches else Verdict.WRONG

    if answer.value is None:
        return Verdict.NO_ANSWER
    truth = float(truth)
    value = convert(answer.value, answer.units, question.scale.unit)
    if value is None:
        return Verdict.WRONG_UNITS
    # The slack keeps rounding error from rejecting a value at the tolerance.
    tolerance = question.scale.tolerance(truth) * (1 + 1e-9)
    close = math.isfinite(value) and abs(value - truth) <= tolerance
    return Verdict.CORRECT if close else Verdict.WRONG
