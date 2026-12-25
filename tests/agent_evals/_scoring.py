"""Mechanical scoring of an agent's structured answer against ground truth."""

from __future__ import annotations

import math
import re
import unicodedata
from enum import StrEnum

from ._model import LabelScale, Question, Reply, Status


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
    "ratio": ("ratio", 1.0),
    "fold": ("ratio", 1.0),
    "x": ("ratio", 1.0),
    "×": ("ratio", 1.0),
    "dimensionless": ("ratio", 1.0),
    "unitless": ("ratio", 1.0),
    "none": ("ratio", 1.0),
    "%": ("ratio", 1e-2),
    "V": ("voltage", 1e3),
    "mV": ("voltage", 1.0),
    "μV": ("voltage", 1e-3),
    "s": ("time", 1e3),
    "ms": ("time", 1.0),
    "μs": ("time", 1e-3),
    "Hz": ("frequency", 1.0),
    "kHz": ("frequency", 1e3),
    "spikes/s": ("frequency", 1.0),
    "1/s": ("frequency", 1.0),
    "mA/cm2": ("current density", 1e3),
    "μA/cm2": ("current density", 1.0),
    "nA/cm2": ("current density", 1e-3),
    "Ωcm2": ("specific resistance", 1e-3),
    "kΩcm2": ("specific resistance", 1.0),
    "MΩcm2": ("specific resistance", 1e3),
}


def _normalize_unit(unit: str) -> str:
    """Rewrite a unit symbol in the spelling that ``_UNITS`` uses.

    Case is kept, because it separates milli from mega.

    Args:
        unit: A unit symbol in any common spelling.

    Returns:
        The symbol with one spelling of µ, Ω, exponents and products.
    """
    symbol = unicodedata.normalize("NFKC", unit).replace("\N{MINUS SIGN}", "-")
    symbol = re.sub(r"[\s·⋅•*^]", "", symbol)
    symbol = re.sub(r"[Oo]hms?", "Ω", symbol)
    symbol = re.sub(r"^u(?=[AVs])", "μ", symbol)
    return symbol.replace("cm-2", "/cm2").replace("//", "/")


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
    """Return a label in a form that ignores case and word separators.

    Args:
        label: A label.

    Returns:
        The normalized label.
    """
    return re.sub(r"[\s_-]+", "_", label.strip()).casefold()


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
        TypeError: If ``truth`` does not have the type the scale needs.
    """
    if reply.status is Status.INFRASTRUCTURE_ERROR:
        return Verdict.NOT_SCORED
    answer = reply.answer
    if reply.status is not Status.ANSWERED or answer is None:
        return Verdict.NO_ANSWER

    if isinstance(question.scale, LabelScale):
        if not isinstance(truth, str):
            raise TypeError(f"{question.id}: truth {truth!r} is not a label")
        if answer.label is None:
            return Verdict.NO_ANSWER
        matches = _normalize_label(answer.label) == _normalize_label(truth)
        return Verdict.CORRECT if matches else Verdict.WRONG

    if isinstance(truth, str):
        raise TypeError(f"{question.id}: truth {truth!r} is not a number")
    if answer.value is None:
        return Verdict.NO_ANSWER
    value = convert(answer.value, answer.units, question.scale.unit)
    if value is None:
        return Verdict.WRONG_UNITS
    # The slack keeps rounding error from rejecting a value at the tolerance.
    tolerance = question.scale.tolerance(truth) * (1 + 1e-9)
    close = math.isfinite(value) and abs(value - truth) <= tolerance
    return Verdict.CORRECT if close else Verdict.WRONG
