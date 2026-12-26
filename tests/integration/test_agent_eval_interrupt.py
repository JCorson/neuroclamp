"""Tests that stopping the agent eval command stops the agents it started."""

import os
import signal
import time
from pathlib import Path

import pytest

from tests._eval_command import EvalCommand

pytest.importorskip("mcp")


@pytest.fixture
def command(tmp_path: Path) -> EvalCommand:
    """The eval command, unable to reach a model."""
    return EvalCommand(tmp_path)


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="needs process groups")
@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("workers", ["-n0", "-n1"])
def test_stopping_the_evals_stops_the_agents(
    command: EvalCommand, number: signal.Signals, workers: str
) -> None:
    """Agents do not go on using the account after the run is stopped."""
    process = command.start(
        "tests/agent_evals",
        "--eval-questions=relay-rebound-burst",
        f"--eval-output={command.output}",
        workers,
        HANG="1",
    )
    deadline = time.monotonic() + 40
    while not command.pids() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert command.pids()
    os.killpg(process.pid, number)
    process.communicate(timeout=30)
    for pid in command.pids():
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, signal.SIGKILL)
            pytest.fail("an agent is still running")
