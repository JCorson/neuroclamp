"""Tests of ``neuroclamp audit`` on the shipped presets."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from neuroclamp import NEURON_PRESETS
from neuroclamp.constants import CORTICAL_PYRAMIDAL
from neuroclamp_cli.cli import main
from tests.agent_evals._ground_truth import preset_neuron


def test_every_shipped_preset_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """No preset has a value out of range that is not a known deviation.

    Args:
        capsys: Pytest output capture.
    """
    assert main(["audit"]) == 0

    output = capsys.readouterr().out
    assert f"## {CORTICAL_PYRAMIDAL}: PASS" in output
    assert "not checked: " in output


def test_failing_preset_sets_the_exit_code_and_drafts_an_issue(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A preset with more Ih fails its sag target, and gets a draft in the directory.

    Args:
        capsys: Pytest output capture.
        monkeypatch: Pytest patching helper.
        tmp_path: Pytest temporary directory.
    """
    changed = preset_neuron(CORTICAL_PYRAMIDAL, g_h=0.4)
    monkeypatch.setitem(NEURON_PRESETS, CORTICAL_PYRAMIDAL, lambda: changed)
    drafts = tmp_path / "new" / "drafts"

    assert main(["audit", CORTICAL_PYRAMIDAL, "--json", "--issues", str(drafts)]) == 1

    output = json.loads(capsys.readouterr().out)
    assert output["passed"] is False
    (report,) = output["reports"]
    statuses = {r["metric"]: r["status"] for r in report["results"]}
    assert statuses["sag_ratio"] == "fail"
    (draft,) = drafts.iterdir()
    text = draft.read_text(encoding="utf-8")
    assert "sag ratio" in text
    # The sag is a known deviation that got worse, so the draft names its issue.
    assert "worse than the known deviation" in text
    assert "/issues/572" in text


def test_output_is_utf8_whatever_the_locale() -> None:
    """Redirected output on Windows defaults to an encoding without Ω."""
    result = subprocess.run(
        [sys.executable, "-m", "neuroclamp_cli", "audit", CORTICAL_PYRAMIDAL],
        capture_output=True,
        env=os.environ | {"PYTHONIOENCODING": "cp1252"},
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "MΩ" in result.stdout.decode("utf-8")


def test_unknown_preset_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    """A misspelled name gives exit code 2 and no report.

    Args:
        capsys: Pytest output capture.
    """
    assert main(["audit", "No such neuron"]) == 2
    assert capsys.readouterr().out == ""
