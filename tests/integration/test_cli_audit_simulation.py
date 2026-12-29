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
    """No preset fails, and no known deviation is listed that is resolved.

    An entry left in the target file after its cause is fixed would excuse the
    same deviation if it came back.

    Args:
        capsys: Pytest output capture.
    """
    assert main(["audit", "--json"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["passed"] is True
    assert output["without_targets"]
    resolved = [
        (report["neuron_preset"], result["metric"])
        for report in output["reports"]
        for result in report["results"]
        if result["status"] == "resolved_deviation"
    ]
    assert output["reports"]
    assert resolved == [], "remove their known_deviation from the target file"


def test_failing_preset_sets_the_exit_code_and_drafts_an_issue(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A preset with a large K⁺ leak rests too low, and gets a draft in the directory.

    Args:
        capsys: Pytest output capture.
        monkeypatch: Pytest patching helper.
        tmp_path: Pytest temporary directory.
    """
    changed = preset_neuron(CORTICAL_PYRAMIDAL, g_KL=0.5)
    monkeypatch.setitem(NEURON_PRESETS, CORTICAL_PYRAMIDAL, lambda: changed)
    drafts = tmp_path / "new" / "drafts"

    assert main(["audit", CORTICAL_PYRAMIDAL, "--json", "--issues", str(drafts)]) == 1

    output = json.loads(capsys.readouterr().out)
    assert output["passed"] is False
    (report,) = output["reports"]
    statuses = {r["metric"]: r["status"] for r in report["results"]}
    assert statuses["resting_potential"] == "fail"
    (draft,) = drafts.iterdir()
    text = draft.read_text(encoding="utf-8")
    assert "resting potential" in text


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
