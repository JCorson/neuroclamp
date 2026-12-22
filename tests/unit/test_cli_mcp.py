"""Tests for ``neuroclamp mcp`` without the ``agent`` extra."""

import sys

import pytest

from neuroclamp_cli import cli


def test_mcp_without_the_agent_extra_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command fails with an install hint, and prints nothing to stdout.

    Args:
        monkeypatch: Pytest fixture used to hide the ``mcp`` package.
        capsys: Pytest output-capture fixture.
    """
    monkeypatch.setitem(sys.modules, "mcp", None)

    assert cli.main(["mcp"]) == 1

    captured = capsys.readouterr()
    assert 'pip install "neuroclamp[agent]"' in captured.err
    assert captured.out == ""
