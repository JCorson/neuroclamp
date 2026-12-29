"""Tests for the audit's report and draft issues (no simulation runs)."""

import dataclasses
import json

import pytest

from neuroclamp.constants import PURKINJE
from neuroclamp_agent import TargetReport, to_jsonable
from neuroclamp_agent._battery import Conditions
from neuroclamp_agent._targets import Target, TargetSet
from neuroclamp_agent.audit import audit_presets, draft_issue, format_audit
from neuroclamp_agent.results import (
    AuditReport,
    Citation,
    KnownDeviation,
    TargetResult,
    TargetStatus,
)

_SOURCE = Citation("Author (2000), Journal 1:1", "10.1000/1", "Cells", "31 °C")


def _result(
    metric: str, status: TargetStatus, value: float | None = 1.0
) -> TargetResult:
    """Build a result in ms with the range 2 to 4.

    Args:
        metric: The metric.
        status: Its status.
        value: The neuron's value.

    Returns:
        The result.
    """
    known = KnownDeviation("Too much leak.", 0.5, "https://example.org/7")
    return TargetResult(
        metric=metric,
        status=status,
        value=value,
        low=2.0,
        high=4.0,
        published_mean=3.0,
        published_sd=0.5,
        cell_count=9,
        unit="ms",
        undefined_reason="It never rests." if value is None else None,
        note=None,
        known_deviation=known if status == "known_deviation" else None,
    )


def _report(*results: TargetResult) -> TargetReport:
    """Build a report of a made-up preset.

    Args:
        *results: Its results.

    Returns:
        The report.
    """
    return TargetReport("Some Neuron", {}, _SOURCE, 304.15, results, 5)


@pytest.mark.parametrize(
    ("status", "passed"),
    [
        ("pass", True),
        ("known_deviation", True),
        ("resolved_deviation", True),
        ("informational", True),
        ("fail", False),
        ("undefined", False),
    ],
)
def test_only_failures_and_undefined_values_fail_the_audit(
    status: TargetStatus, passed: bool
) -> None:
    """One result decides whether the audit passes and whether an issue is drafted.

    Args:
        status: Status of the second result.
        passed: Whether the audit passes.
    """
    report = _report(_result("rheobase", "pass"), _result("half_width", status))

    assert (report.regressions == ()) == passed
    assert (draft_issue(report) is None) == passed


def test_report_shows_the_verdict_reasons_and_unchecked_presets() -> None:
    """The Markdown names what failed, why a deviation is known, and what is missing."""
    bad = _report(
        _result("half_width", "fail"),
        _result("time_constant", "known_deviation"),
        _result("spike_threshold", "undefined", None),
    )
    good = dataclasses.replace(bad, neuron_preset="Other", results=())
    text = format_audit(AuditReport(False, (bad, good), ("Third",)))

    assert "## Some Neuron: FAIL, with 1 known deviation\n" in text
    assert "## Other: PASS\n" in text
    assert "| half width | 1 ms | 2 to 4 ms | 3 ± 0.5 ms | **FAIL** |" in text
    assert "Too much leak. Tracked in https://example.org/7." in text
    assert "It never rests." in text
    assert "not checked: Third." in text


def test_draft_issue_covers_only_the_regressions() -> None:
    """A known deviation has its own issue, so the draft leaves it out."""
    draft = draft_issue(
        _report(_result("half_width", "fail"), _result("rheobase", "known_deviation"))
    )

    assert draft is not None
    assert draft.startswith("# Some Neuron: half width outside")
    assert "rheobase" not in draft
    assert "https://doi.org/10.1000/1" in draft


def test_draft_title_tells_a_failure_from_a_missing_value() -> None:
    """A value that does not exist is not called out of range."""
    draft = draft_issue(
        _report(_result("rheobase", "fail"), _result("half_width", "undefined", None))
    )

    assert draft is not None
    title = draft.splitlines()[0]
    assert title.endswith(
        "rheobase outside the accepted range; half width cannot be measured"
    )


def test_audit_converts_to_json_with_units() -> None:
    """The report has a JSON form, in which an undefined value is null."""
    audit = AuditReport(False, (_report(_result("half_width", "undefined", None)),), ())
    converted = json.loads(json.dumps(to_jsonable(audit), allow_nan=False))

    assert converted["passed"] is False
    assert converted["reports"][0]["results"][0]["value"] is None
    assert converted["units"]["reports"]["temperature"] == "K"


def test_unknown_preset_is_an_error_that_lists_the_presets() -> None:
    """A misspelled name does not pass as a preset without targets."""
    with pytest.raises(ValueError, match=PURKINJE):
        audit_presets(["No such neuron"])


def test_preset_without_targets_is_listed_as_not_checked() -> None:
    """Naming a preset without targets reports that instead of passing it silently."""
    audit = audit_presets([PURKINJE])

    assert audit.reports == ()
    assert audit.without_targets == (PURKINJE,)


@pytest.mark.parametrize(
    ("value", "status", "names_issue"),
    [(0.7, "fail", True), (0.0, "fail", False), (None, "undefined", False)],
)
def test_only_a_worse_known_deviation_is_blamed_on_its_issue(
    value: float | None,
    status: TargetStatus,
    names_issue: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Too little sag, or none to measure, is not the known excess of sag.

    Args:
        value: Sag ratio of a made-up preset, which is known to reach 0.6 where
            0.1 to 0.3 is accepted.
        status: Its status.
        names_issue: Whether the report and the draft name the known issue.
        monkeypatch: Pytest patching helper.
    """
    link = "https://example.org/issues/7"
    known = KnownDeviation("Too much Ih.", 0.6, link)
    sag = Target("sag_ratio", 0.2, 0.05, 9, known_deviation=known)
    report = _report(_result("sag_ratio", status, value))
    targets = TargetSet(
        report.neuron_preset, _SOURCE, Conditions(500.0, 7.5, 20.0, 304.15), (sag,)
    )
    monkeypatch.setattr(
        "neuroclamp_agent.audit.target_sets", lambda: {report.neuron_preset: targets}
    )
    draft = draft_issue(report)

    assert draft is not None
    assert (link in draft) == names_issue
    assert ("worse than the known deviation" in draft) == names_issue
    assert ("instead of filing another" in draft) == names_issue
    assert (link in format_audit(AuditReport(False, (report,), ()))) == names_issue
