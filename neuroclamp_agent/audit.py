"""Check of every neuron preset against its published targets.

``neuroclamp audit`` runs it. It changes no preset and files no issue: it reports
which values are out of range, and drafts issue text for a person to edit and file.
It needs neither a model nor the ``agent`` extra.
"""

from collections.abc import Iterable, Sequence

from neuroclamp.presets import NEURON_PRESETS

from ._targets import target_sets
from .results import AuditReport, TargetReport, TargetResult, ToolError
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


def audit_presets(names: Iterable[str] | None = None) -> AuditReport:
    """Check neuron presets against their published targets.

    Args:
        names: Neuron preset names, or ``None`` for every preset.

    Returns:
        A report for each preset that has targets, and the names of the others.

    Raises:
        ValueError: If a name is not a neuron preset.
    """
    selected = tuple(NEURON_PRESETS if names is None else dict.fromkeys(names))
    for name in selected:
        if name not in NEURON_PRESETS:
            raise ValueError(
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
        reports=tuple(reports),
        without_targets=tuple(name for name in selected if name not in target_sets()),
    )


def _number(value: float | None, unit: str) -> str:
    """Format a value with its unit.

    Args:
        value: The value, or ``None``.
        unit: Its unit, empty for a ratio.

    Returns:
        The value to three significant digits, or a dash.
    """
    return "–" if value is None else f"{value:.3g} {unit}".rstrip()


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
            f"| {r.low:.3g} to {r.high:.3g}{unit} "
            f"| {r.published_mean:.3g} ± {r.published_sd:.3g}{unit} "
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
            elif r.undefined_reason is not None:
                lines.append(f"- Undefined, {metric}: {r.undefined_reason}")
        if lines[-1]:
            lines.append("")
    if audit.without_targets:
        names = ", ".join(audit.without_targets)
        lines += [f"No published targets, so not checked: {names}.", ""]
    return "\n".join(lines)


def draft_issue(report: TargetReport) -> str | None:
    """Draft the text of an issue about a preset's regressions.

    Args:
        report: The report of one preset.

    Returns:
        Markdown that starts with a title, or ``None`` when nothing regressed.
    """
    if not report.regressions:
        return None
    metrics = ", ".join(r.metric.replace("_", " ") for r in report.regressions)
    lines = [
        f"# {report.neuron_preset}: {metrics} outside the published range",
        "",
        _source_line(report),
        "",
        *_table(report.regressions),
        "",
    ]
    for r in report.regressions:
        notes = [text for text in (r.undefined_reason, r.note) if text]
        if notes:
            lines.append(f"- {r.metric.replace('_', ' ')}: {' '.join(notes)}")
    if lines[-1]:
        lines.append("")
    lines += [
        f'Reproduce with `neuroclamp audit "{report.neuron_preset}"`.',
        "",
        "To do before filing: find the change that caused this, and decide whether "
        "to correct the preset or to record a known deviation with its reason.",
        "",
    ]
    return "\n".join(lines)
