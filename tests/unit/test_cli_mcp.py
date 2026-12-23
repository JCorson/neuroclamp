"""Tests for how ``neuroclamp mcp`` starts and stops."""

import json
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}


@pytest.mark.parametrize("missing", ["mcp", "mcp.server.mcpserver"])
def test_mcp_without_a_usable_sdk_says_how_to_install_it(missing: str) -> None:
    """A missing or incompatible SDK gives an install hint and no stdout output.

    Args:
        missing: The module that cannot be imported.
    """
    code = (
        f"import sys; sys.modules[{missing!r}] = None\n"
        "from neuroclamp_cli.cli import main\n"
        "raise SystemExit(main(['mcp']))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 1
    assert 'pip install "neuroclamp[agent]"' in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ctrl_c_stops_a_server_that_is_waiting_for_input() -> None:
    """SIGINT ends the server while its standard input is still open."""
    pytest.importorskip("mcp")
    command = shutil.which("neuroclamp", path=str(Path(sys.executable).parent))
    assert command is not None, "the neuroclamp console script is not installed"
    with subprocess.Popen(
        [command, "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(_INITIALIZE) + "\n")
            proc.stdin.flush()
            assert json.loads(proc.stdout.readline())["id"] == 1

            proc.send_signal(signal.SIGINT)

            assert proc.wait(timeout=10) == -signal.SIGINT
        finally:
            proc.kill()
