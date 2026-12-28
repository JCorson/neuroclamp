"""Check of every neuron preset against its published targets.

``neuroclamp audit`` runs it. It changes no preset and files no issue: it reports
which values are out of range, and drafts issue text for a person to edit and file.
It needs neither a model nor the ``agent`` extra.
"""

import re
from collections.abc import Iterable, Sequence

from neuroclamp.presets import NEURON_PRESETS

from ._targets import target_sets
from .results import (
    AuditReport,
    KnownDeviation,
    TargetReport,
    TargetResult,
    ToolError,
)
from .tools import check_targets

#: How each status reads in a report.
_STATUS_LABELS = {
    "pass": "pass",
    "fail": "**FAIL**",
    "undefined": "**UNDEFINED**",
    "known_deviation": "known deviation",
    "resolved_deviation": "resolved deviation",
    "informational": "not judged",
}


class UnknownPresetError(ValueError):
    """A name that is not a neuron preset."""


def audit_presets(names: Iterable[str] | None = None) -> AuditReport:
    """Check neuron presets against their published targets.

    Args:
        names: Neuron preset names, or ``None`` for every preset.

    Returns:
        A report for each preset that has targets, and the names of the others.

    Raises:
        UnknownPresetError: If a name is not a neuron preset.
        RuntimeError: If a preset with targets cannot be checked.
    """
    selected = tuple(NEURON_PRESETS if names is None else dict.fromkeys(names))
    for name in selected:
        if name not in NEURON_PRESETS:
            raise UnknownPresetError(
                f"Unknown neuron preset {name!r}. The presets are: "
                f"{', '.join(NEURON_PRESETS)}."
            )
    reports = []
    for name in selected:
        if name in target_sets():
            report = check_targets(name)
            if isinstance(report, ToolError):
                raise RuntimeError(f"{name}: {report.message}")
            reports.append(report)
    return AuditReport(
        passed=not any(report.regressions for report in reports),
        reports=tuple(reports),
        without_targets=tuple(name for name in selected if name not in target_sets()),
    )


def _number(value: float | None, unit: str) -> str:
    """Format a value with its unit.

    Args:
        value: The value, or ``None``.
        unit: Its unit, empty for a ratio.

    Returns:
        The value to four significant digits, or a dash.
    """
    return "–" if value is None else f"{value:.4g} {unit}".rstrip()


def _table(results: Sequence[TargetResult]) -> list[str]:
    """Format results as a Markdown table.

    Args:
        results: The results.

    Returns:
        The lines of the table.
    """
    lines = [
        "| Metric | Preset | Accepted range | Published mean ± SD | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        unit = f" {r.unit}" if r.unit else ""
        lines.append(
            f"| {r.metric.replace('_', ' ')} | {_number(r.value, r.unit)} "
            f"| {r.low:.4g} to {r.high:.4g}{unit} "
            f"| {r.published_mean:.4g} ± {r.published_sd:.4g}{unit} "
            f"| {_STATUS_LABELS[r.status]} |"
        )
    return lines


def _source_line(report: TargetReport) -> str:
    """Describe where the published values of a report come from.

    Args:
        report: The report.

    Returns:
        One Markdown sentence.
    """
    source = report.source
    return (
        f"Compared with [{source.citation}](https://doi.org/{source.doi}): "
        f"{source.preparation}, recorded at {source.temperature}. Simulated at "
        f"{report.temperature - 273.15:.0f} °C."
    )


def _exceeded_deviation(
    report: TargetReport, result: TargetResult
) -> KnownDeviation | None:
    """Return the known deviation that a regression goes beyond.

    An audit checks presets without parameter changes, so what the target file
    says about the preset applies to a regression too, if the value lies past the
    limit. A missing value, or one on the other side of the range, has another
    cause.

    Args:
        report: The report of one preset.
        result: One of its regressions.

    Returns:
        The deviation in the target file, or ``None`` when it does not
        explain the regression.
    """
    targets = target_sets().get(report.neuron_preset)
    for target in targets.targets if targets else ():
        known = target.known_deviation
        if target.metric != result.metric or known is None or result.value is None:
            continue
        above = known.limit > target.high
        if result.value > known.limit if above else result.value < known.limit:
            return known
    return None


def _regression_line(report: TargetReport, result: TargetResult) -> str | None:
    """Explain a regression.

    Args:
        report: The report of one preset.
        result: One of its regressions.

    Returns:
        A Markdown list item, or ``None`` when there is nothing to add to the table.
    """
    parts = [result.undefined_reason] if result.undefined_reason else []
    known = _exceeded_deviation(report, result)
    if known is not None:
        tracked = f", tracked in {known.issue}" if known.issue else ""
        limit = f"(limit {_number(known.limit, result.unit)})"
        parts.append(f"This is worse than the known deviation {limit}{tracked}.")
    if not parts:
        return None
    return f"- Regression, {result.metric.replace('_', ' ')}: {' '.join(parts)}"


def _verdict(report: TargetReport) -> str:
    """Summarize a report, so that known deviations do not read as a clean pass.

    Args:
        report: The report.

    Returns:
        The verdict with the number of known deviations.
    """
    known = sum(r.status == "known_deviation" for r in report.results)
    verdict = "FAIL" if report.regressions else "PASS"
    if not known:
        return verdict
    return f"{verdict}, with {known} known deviation{'s' if known > 1 else ''}"


def format_audit(audit: AuditReport) -> str:
    """Format an audit as Markdown.

    Args:
        audit: The audit.

    Returns:
        A table for each preset, with the reasons for its deviations.
    """
    lines = ["# Preset audit", ""]
    for report in audit.reports:
        lines += [f"## {report.neuron_preset}: {_verdict(report)}", ""]
        lines += [_source_line(report), ""]
        lines += [*_table(report.results), ""]
        for r in report.results:
            metric = r.metric.replace("_", " ")
            if r.known_deviation is not None:
                issue = r.known_deviation.issue
                tracked = f" Tracked in {issue}." if issue else ""
                lines.append(f"- Known, {metric}: {r.known_deviation.reason}{tracked}")
            elif r.status == "resolved_deviation":
                lines.append(
                    f"- Resolved, {metric}: now in range, so its known_deviation "
                    "entry can be removed from the target file."
                )
            elif r in report.regressions:
                if line := _regression_line(report, r):
                    lines.append(line)
            elif r.undefined_reason is not None:
                lines.append(f"- Undefined, {metric}: {r.undefined_reason}")
            if r.note is not None:
                lines.append(f"- Note, {metric}: {r.note}")
        if lines[-1]:
            lines.append("")
    if audit.without_targets:
        names = ", ".join(audit.without_targets)
        lines += [f"No published targets, so not checked: {names}.", ""]
    return "\n".join(lines)


def draft_name(report: TargetReport) -> str:
    """Return the file name for the draft issue of a preset.

    Args:
        report: The report of one preset.

    Returns:
        The preset's name in lower case, joined with hyphens, as a ``.md`` file.
    """
    words = re.findall(r"[a-z0-9]+", report.neuron_preset.lower())
    return f"{'-'.join(words)}.md"


def draft_issue(report: TargetReport) -> str | None:
    """Draft the text of an issue about a preset's regressions.

    Args:
        report: The report of one preset.

    Returns:
        Markdown that starts with a title, or ``None`` when nothing regressed.
    """
    regressions = report.regressions
    if not regressions:
        return None
    titles = []
    for status, text in (
        ("fail", "outside the accepted range"),
        ("undefined", "cannot be measured"),
    ):
        metrics = [
            r.metric.replace("_", " ") for r in regressions if r.status == status
        ]
        if metrics:
            titles.append(f"{', '.join(metrics)} {text}")
    lines = [f"# {report.neuron_preset}: {'; '.join(titles)}", ""]
    lines += [_source_line(report), "", *_table(regressions), ""]
    for r in regressions:
        if line := _regression_line(report, r):
            lines.append(line)
        if r.note is not None:
            lines.append(f"- Note, {r.metric.replace('_', ' ')}: {r.note}")
    if lines[-1]:
        lines.append("")
    advice = (
        "To do before filing: find the change that caused this, and decide whether "
        "to correct the preset or to record a known deviation with its reason."
    )
    if any(_exceeded_deviation(report, r) for r in regressions):
        advice += (
            " Where a known deviation got worse, comment on the issue that tracks it "
            "instead of filing another."
        )
    lines += [f'Reproduce with `neuroclamp audit "{report.neuron_preset}"`.', ""]
    lines += [advice, ""]
    return "\n".join(lines)
