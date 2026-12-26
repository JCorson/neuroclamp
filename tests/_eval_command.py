"""The agent eval command with a stand-in for Claude Code, for its tests."""

import os
import subprocess
import sys
from pathlib import Path

_REPOSITORY = Path(__file__).parents[1]

#: Answers every question with "yes", or hangs when told to.
_STAND_IN = """
import json, os, sys, time
if sys.argv[1] == "auth":
    print(json.dumps({"loggedIn": "LOGGED_OUT" not in os.environ}))
elif sys.argv[1] == "-p":
    open(os.environ["ASKED"], "a").write(f"{os.getpid()}\\n")
    server = {"name": "neuroclamp", "status": os.environ.get("SERVER", "connected")}
    tools = ["mcp__neuroclamp__sfa"]
    init = {"type": "system", "subtype": "init", "tools": tools}
    print(json.dumps(init | {"mcp_servers": [server]}), flush=True)
    if "HANG" in os.environ:
        time.sleep(60)
    answer = {"prose": "", "value": None, "units": None, "label": "yes"}
    result = {"type": "result", "subtype": "success", "structured_output": answer}
    print(json.dumps(result))
"""


class EvalCommand:
    """The eval command with a stand-in ``claude`` first on the path."""

    def __init__(self, directory: Path) -> None:
        """Write the stand-in.

        Args:
            directory: An empty directory.
        """
        executable = directory / "claude"
        executable.write_text(f"#!{sys.executable}\n{_STAND_IN}")
        executable.chmod(0o755)
        self.output = directory / "results"
        self.asked = directory / "asked"
        self.asked.touch()
        self._path = f"{directory}{os.pathsep}{os.environ['PATH']}"

    def start(self, *arguments: str, **environment: str) -> subprocess.Popen[str]:
        """Start pytest in the repository.

        Args:
            *arguments: Arguments of pytest.
            **environment: Settings for the stand-in.

        Returns:
            The process, in its own process group.
        """
        settings = {"PATH": self._path, "ASKED": str(self.asked)} | environment
        return subprocess.Popen(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *arguments],
            cwd=_REPOSITORY,
            env=os.environ | settings,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    def run(self, *options: str, **environment: str) -> tuple[int, str]:
        """Run two yes/no questions whose answers are yes and no.

        Args:
            *options: Further arguments of pytest.
            **environment: Settings for the stand-in.

        Returns:
            The exit code and the output.
        """
        process = self.start(
            "tests/agent_evals",
            "--eval-questions=relay-rebound-burst,fast-spiking-rebound-burst",
            f"--eval-output={self.output}",
            *options,
            **environment,
        )
        output, _ = process.communicate(timeout=60)
        return process.returncode, output

    def pids(self) -> list[int]:
        """Return the process IDs of the agents that were asked a question."""
        return [int(line) for line in self.asked.read_text().split()]
