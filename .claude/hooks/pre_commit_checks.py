#!/usr/bin/env python3
"""PreToolUse hook: gate `git commit` on the per-commit checks in CLAUDE.md.

Reads the hook payload on stdin. Exits 0 to let the command run, or 2 to block
it, with the reason on stderr for Claude to read. It is a guardrail against
forgetting, not a security boundary: a commit made by a script is not seen.
"""

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START = r"(?:^|[;&|(\n])\s*"
ARG = r"""(?:"[^"]*"|'[^']*'|[^\s;&|]+)"""
COMMIT = re.compile(
    START + r"(?:\w+=\S*\s+)*git(?P<opts>(?:\s+-[Cc]\s+" + ARG + r"|\s+--?[\w-]+"
    r"(?:=\S+)?)*)\s+commit(?![\w-])"
)
CD = re.compile(START + r"cd\s+(" + ARG + ")")
DASH_C = re.compile(r"\s-C\s+(" + ARG + ")")

# Total time for the checks, below the hook's own timeout in settings.json: a
# hook that times out lets the command through, while this blocks it.
BUDGET_S = 540
MAX_OUTPUT = 4000

FAST = [
    ["uvx", "ruff", "check", "."],
    ["uvx", "ruff", "format", "--check", "."],
    ["uvx", "ty@latest", "check"],
]
UNIT = ["uv", "run", "--frozen", "-m", "pytest", "-q", "tests/unit"]
UI = ["uv", "run", "--frozen", "-m", "pytest", "-q", "tests/ui", "tests/e2e"]
DOCS = ["uv", "run", "--frozen", "--group=docs", "mkdocs", "build", "--strict"]
RUST = [
    ["cargo", "fmt", "--check"],
    ["cargo", "clippy", "--all-targets", "--", "-D", "warnings"],
    ["cargo", "test", "--no-default-features"],
]


def block(message):
    """Block the tool call and tell Claude why.

    Args:
        message: The reason, written to stderr.
    """
    print(message, file=sys.stderr)
    sys.exit(2)


def git(cwd, *args):
    """Run a git command.

    Args:
        cwd: Directory to run it in.
        *args: The git arguments.

    Returns:
        Its output, or None if it fails.
    """
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return done.stdout.rstrip("\n") if done.returncode == 0 else None


def common_dir(cwd):
    """Find the .git directory shared by all worktrees of a repository.

    Args:
        cwd: A directory in the repository.

    Returns:
        The absolute path, or None outside a repository.
    """
    return git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")


def commit_dir(command, match, cwd):
    """Find the directory the commit runs in, following `cd` and `git -C`.

    Args:
        command: The shell command.
        match: The match of `COMMIT` in it.
        cwd: Directory the command starts in.

    Returns:
        The directory, which may not exist if the command could not be parsed.
    """
    moves = [m[1] for m in CD.finditer(command[: match.start() + 1])]
    moves += DASH_C.findall(match["opts"])
    path = Path(cwd)
    for move in moves:
        path /= os.path.expandvars(os.path.expanduser(move.strip("\"'")))
    return path


def run(cmd, cwd, deadline):
    """Run one check.

    Args:
        cmd: The command and its arguments.
        cwd: Directory to run it in.
        deadline: `time.monotonic()` value at which to give up.

    Returns:
        A failure report, or None if the check passed.
    """
    label = " ".join(cmd)
    try:
        done = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=max(1, deadline - time.monotonic()),
        )
    except subprocess.TimeoutExpired:
        return f"$ {label}\ntimed out"
    except OSError as error:
        return f"$ {label}\ncould not run: {error}"
    if done.returncode == 0:
        return None
    return f"$ {label}  (exit {done.returncode})\n{done.stdout[-MAX_OUTPUT:]}"


def run_groups(groups, deadline):
    """Run groups of checks side by side, and the checks of each group in order.

    Args:
        groups: Pairs of a list of commands and the directory to run them in.
        deadline: `time.monotonic()` value at which to give up.

    Returns:
        The failure reports.
    """

    def run_group(group):
        """Run one group in order.

        Args:
            group: The commands and their directory.

        Returns:
            The failure reports.
        """
        cmds, cwd = group
        return [f for cmd in cmds if (f := run(cmd, cwd, deadline))]

    with ThreadPoolExecutor() as pool:
        return [f for found in pool.map(run_group, groups) for f in found]


def main():
    """Run the checks if the command is a commit in this repository."""
    payload = json.load(sys.stdin)
    command = payload.get("tool_input", {}).get("command", "")
    match = COMMIT.search(command)
    if not match:
        return

    cwd = commit_dir(command, match, payload.get("cwd") or os.getcwd())
    if not cwd.is_dir():
        block(
            f"Commit hook: cannot tell where this commits ({cwd}). Run "
            "`git commit` on its own, from the checkout's directory."
        )
    project = os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).parents[2]
    if common_dir(cwd) != common_dir(project):
        return  # Another repository, with its own rules.
    root = Path(git(cwd, "rev-parse", "--show-toplevel"))

    if git(root, "branch", "--show-current") == "main":
        block(
            "Commit blocked: this checkout is on `main`. Create a branch first, "
            "in a separate command, then commit."
        )

    # The command may stage files itself (`git add x && git commit`), so look at
    # every changed file, and at paths named in the command, not just the index.
    status = git(root, "status", "--porcelain", "-uall") or ""
    changed = [p for line in status.splitlines() for p in line[3:].split(" -> ")]

    def touches(folder):
        """Check whether the commit may include changes in a folder.

        Args:
            folder: Path from the repository root, ending in a slash.

        Returns:
            True if a changed file is in it or the command names it.
        """
        return folder in command or any(p.startswith(folder) for p in changed)

    deadline = time.monotonic() + BUDGET_S
    failures = run_groups([([cmd], root) for cmd in FAST], deadline)
    if not failures:
        # One group for pytest, which already uses every core.
        tests = [UNIT, UI] if touches("neuroclamp_ui/") else [UNIT]
        groups = [(tests, root)]
        if touches("docs/") or "mkdocs.yml" in changed:
            groups.append(([DOCS], root))
        if touches("rust/"):
            groups.append((RUST, root / "rust"))
        failures = run_groups(groups, deadline)
    if failures:
        block(
            "Commit blocked: per-commit checks failed on the working tree in "
            f"{root} (unstaged changes included). Fix them and commit again.\n\n"
            + "\n\n".join(failures)
        )


if __name__ == "__main__":
    # The hook may start without the login shell's PATH.
    home = Path.home()
    os.environ["PATH"] += f":{home}/.local/bin:{home}/.cargo/bin"
    main()
