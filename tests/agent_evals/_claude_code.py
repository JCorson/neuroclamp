"""Eval target: headless Claude Code driving the ``neuroclamp`` MCP server.

Claude Code runs in an empty directory outside the repository, with a fixed
system prompt, no settings files, and no tools besides those of the MCP server
of this checkout. The model therefore cannot read the ground truth, and
results depend as little as possible on the Claude Code version and on the
user's environment.

Claude Code itself tells the model a few things, such as the date and, with a
subscription login, the email address of the account. Email addresses are
removed from the text that goes into a report.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ._model import (
    SIMULATION_TOOLS,
    Answer,
    FitAnswer,
    Reply,
    Status,
    Task,
    ToolCall,
    Usage,
)
from ._scenario import Scenario

SYSTEM_PROMPT = (
    "You are an electrophysiologist who answers questions about simulated neurons "
    "by running experiments with the tools provided. Choose a protocol that "
    "measures what is asked, refine it when its resolution limits the answer, and "
    "report what you measured."
)

#: Prefix that Claude Code puts before the names of the server's tools.
_TOOL_PREFIX = "mcp__neuroclamp__"

#: The tool with which Claude Code collects the structured answer.
_ANSWER_TOOL = "StructuredOutput"

#: How a run that ended with an error is scored, by the ``subtype`` of its
#: result event. Any other error is not the agent's fault.
_ERROR_STATUS = {
    "error_max_budget_usd": Status.BUDGET_EXHAUSTED,
    "error_max_turns": Status.BUDGET_EXHAUSTED,
    "error_max_structured_output_retries": Status.NO_ANSWER,
}

#: Variables that Claude Code needs to log in. Its other variables, such as
#: ``CLAUDE_CODE_EFFORT_LEVEL``, change its behavior and are not passed on.
_LOGIN_VARIABLES = frozenset(
    {
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_USE_VERTEX",
    }
)


def _environment() -> dict[str, str]:
    """Return the environment for Claude Code.

    Returns:
        This process's environment without the variables that change how Claude
        Code behaves.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if name in _LOGIN_VARIABLES
        or not name.startswith(("CLAUDE", "MAX_THINKING_TOKENS"))
    }


def _redact(text: str) -> str:
    """Remove email addresses from a text.

    Args:
        text: Text from the model or from Claude Code.

    Returns:
        The text with each address replaced.
    """
    return re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<email>", text)


def _server_command() -> Path:
    """Return the ``neuroclamp`` command of the running environment.

    Returns:
        The path of the script beside the Python interpreter.
    """
    return Path(sys.executable).with_name("neuroclamp")


def _server(scenario: Scenario | None) -> dict[str, Any]:
    """Return how Claude Code starts the MCP server.

    Args:
        scenario: The change the server makes to a preset, or ``None`` for the
            server that users run.

    Returns:
        The server's entry in the MCP configuration.
    """
    if scenario is None:
        return {"command": str(_server_command()), "args": ["mcp"]}
    return {
        "command": sys.executable,
        "args": ["-m", "tests.agent_evals._scenario", scenario.to_json()],
        # Claude Code starts the server outside the repository.
        "env": {"PYTHONPATH": str(Path(__file__).parents[2])},
    }


def _events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Decode a stream of JSON lines.

    Args:
        lines: Lines of output. Lines that are not JSON objects, such as one cut
            off when the process was killed, are skipped.

    Returns:
        The events.
    """
    events = []
    for line in lines:
        with contextlib.suppress(json.JSONDecodeError):
            event = json.loads(line)
            if isinstance(event, dict):
                events.append(event)
    return events


def _setup_problem(events: Iterable[Mapping[str, Any]]) -> str:
    """Return why the agent did not have exactly the intended tools.

    Args:
        events: The events of a run.

    Returns:
        The problem, or ``""`` if the tools were as intended.
    """
    for event in events:
        if event.get("type") == "system" and event.get("subtype") == "init":
            break
    else:
        return "Claude Code did not start a session"
    servers = {s.get("name"): s.get("status") for s in event.get("mcp_servers", [])}
    if servers != {"neuroclamp": "connected"}:
        return f"expected only a connected neuroclamp server, got {servers}"
    tools = [tool for tool in event.get("tools", []) if tool != _ANSWER_TOOL]
    others = [tool for tool in tools if not tool.startswith(_TOOL_PREFIX)]
    if others:
        return f"the agent was offered other tools: {others}"
    return "" if tools else "the neuroclamp server offered no tools"


def _waiting_for_api(events: Iterable[Mapping[str, Any]]) -> bool:
    """Return whether an unfinished run was held up by the model API.

    Args:
        events: The events of a run that has no result.

    Returns:
        Whether the model never replied, or the last request was being retried.
    """
    relevant = [e for e in events if e.get("type") != "rate_limit_event"]
    replied = any(event.get("type") == "assistant" for event in relevant)
    return not replied or relevant[-1].get("subtype") == "api_retry"


def _sweep_count(result: Mapping[str, Any]) -> int | None:
    """Return how many sweeps a simulation tool's result reports.

    Args:
        result: A ``tool_result`` block.

    Returns:
        The number of sweeps, or ``None`` if the result does not say.
    """
    content = result.get("content")
    if isinstance(content, list):
        content = "".join(block.get("text", "") for block in content)
    with contextlib.suppress(json.JSONDecodeError, TypeError, AttributeError):
        return json.loads(content or "").get("sweep_count")
    return None


def _tool_calls(events: Iterable[Mapping[str, Any]]) -> tuple[ToolCall, ...]:
    """Collect the calls to the server's tools with their outcomes.

    Args:
        events: The events of a run.

    Returns:
        The calls in order. A call without a result counts as failed.
    """
    blocks = [
        block
        for event in events
        if event.get("type") in ("assistant", "user")
        for block in event["message"]["content"]
        if isinstance(block, dict)
    ]
    results = {b["tool_use_id"]: b for b in blocks if b.get("type") == "tool_result"}
    calls = []
    for block in blocks:
        if block.get("type") != "tool_use":
            continue
        if not block["name"].startswith(_TOOL_PREFIX):
            continue
        name = block["name"].removeprefix(_TOOL_PREFIX)
        result = results.get(block["id"])
        ok = result is not None and not result.get("is_error", False)
        sweeps = None
        if ok and result is not None and name in SIMULATION_TOOLS:
            sweeps = _sweep_count(result)
        calls.append(ToolCall(name, block["input"], ok, sweeps))
    return tuple(calls)


def _usage(result: Mapping[str, Any]) -> Usage | None:
    """Add up the usage of every model that a run used.

    Args:
        result: The result event. Its ``modelUsage`` is complete also when a run
            ends early, unlike its ``usage``.

    Returns:
        The usage, or ``None`` if it is not reported.
    """
    models = list(result.get("modelUsage", {}).values())
    if not models:
        return None
    return Usage(
        input_tokens=sum(m["inputTokens"] for m in models),
        output_tokens=sum(m["outputTokens"] for m in models),
        cache_read_tokens=sum(m["cacheReadInputTokens"] for m in models),
        cache_write_tokens=sum(m["cacheCreationInputTokens"] for m in models),
        cost_usd=result.get("total_cost_usd"),
    )


def _answer(output: Mapping[str, Any]) -> Answer | FitAnswer:
    """Read a structured answer.

    Args:
        output: The output, in the form of either answer schema.

    Returns:
        The answer.
    """
    prose = _redact(output["prose"])
    if "reachable" in output:
        proposed = output["conductances"]
        return FitAnswer(
            prose=prose,
            reachable=output["reachable"],
            conductances=None
            if proposed is None
            else {entry["name"]: float(entry["value"]) for entry in proposed},
        )
    value = output["value"]
    return Answer(
        prose=prose,
        value=None if value is None else float(value),
        units=output["units"],
        label=output["label"],
    )


def parse_stream(lines: Iterable[str]) -> Reply:
    """Turn the output of ``claude -p --output-format stream-json`` into a reply.

    Args:
        lines: The lines of the output.

    Returns:
        The reply, with a duration of zero. Its status is
        ``INFRASTRUCTURE_ERROR`` if the agent lacked the intended tools, or if
        the run ended for a reason other than the agent's own work.
    """
    events = _events(lines)
    problem = _setup_problem(events)
    result = next((e for e in events if e.get("type") == "result"), None)
    answer = None
    if problem:
        status = Status.INFRASTRUCTURE_ERROR
    elif result is None:
        status, problem = Status.INFRASTRUCTURE_ERROR, "the run ended without a result"
    elif result.get("is_error") or result.get("subtype") != "success":
        subtype = result.get("subtype", "")
        status = _ERROR_STATUS.get(subtype, Status.INFRASTRUCTURE_ERROR)
        if result.get("api_error_status") is not None:
            status = Status.INFRASTRUCTURE_ERROR
        # The model declining to answer is its own doing.
        if any(str(e.get("subtype")).startswith("model_refusal") for e in events):
            status = Status.NO_ANSWER
        problem = f"{subtype}: {result.get('errors') or result.get('result') or ''}"
    elif (output := result.get("structured_output")) is None:
        status, problem = Status.NO_ANSWER, "no structured answer"
    else:
        status = Status.ANSWERED
        answer = _answer(output)
    return Reply(
        status=status,
        answer=answer,
        tool_calls=_tool_calls(events),
        usage=None if result is None else _usage(result),
        duration_s=0.0,
        detail=_redact(problem),
    )


def _failure(detail: str) -> Reply:
    """Return the reply for a question that could not be put to the agent.

    Args:
        detail: What went wrong.

    Returns:
        The reply.
    """
    return Reply(Status.INFRASTRUCTURE_ERROR, None, (), None, 0.0, _redact(detail))


@dataclass(frozen=True)
class ClaudeCodeTarget:
    """Claude Code with the ``neuroclamp`` MCP server.

    It uses the login of the ``claude`` command, so questions count against
    that account.

    Attributes:
        model: Full ID of the model.
        effort: Reasoning effort of the model.
        max_budget_usd: Limit for one question, at API prices.
        timeout_s: Wall-clock limit for one question in seconds.
        command: The Claude Code executable.
    """

    model: str
    effort: str = "medium"
    max_budget_usd: float = 1.0
    timeout_s: float = 600.0
    command: str = "claude"
    _canceled: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False, compare=False
    )

    @property
    def name(self) -> str:
        """Short name of this kind of agent."""
        return "claude-code"

    def _read(self, *arguments: str) -> str:
        """Run a quick Claude Code subcommand.

        Args:
            *arguments: Its arguments.

        Returns:
            Its standard output, or ``""`` if it cannot run.
        """
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            return subprocess.run(
                [self.command, *arguments],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=_environment(),
                timeout=60,
                check=False,
            ).stdout.strip()
        return ""

    def _login(self) -> Mapping[str, Any]:
        """Return the login state of Claude Code.

        Returns:
            The output of ``claude auth status``, or an empty mapping if it
            cannot be read.
        """
        status = _events([self._read("auth", "status")])
        return status[0] if status else {}

    def unavailable_reason(self) -> str:
        """Return why questions cannot be asked on this machine.

        Returns:
            The reason, or ``""`` if everything needed is there.
        """
        if shutil.which(self.command) is None:
            return "the claude command is not installed"
        if importlib.util.find_spec("mcp") is None or not _server_command().exists():
            return "the MCP server needs the agent extra (uv sync --extra=agent)"
        if not self._login().get("loggedIn"):
            return "Claude Code is not logged in (run: claude auth login)"
        return ""

    def client_info(self) -> Mapping[str, str]:
        """Return the Claude Code settings that may affect results.

        Returns:
            The version, kind of login, limits and system prompt. They hold no
            account details.
        """
        login = self._login()
        method = str(login.get("authMethod", "unknown"))
        if key_source := login.get("apiKeySource"):
            # An API key takes precedence over a subscription and is billed.
            method = f"API key from {key_source}"
        return {
            "Claude Code": self._read("--version"),
            "Login": method,
            "Effort": self.effort,
            "Limits per question": f"${self.max_budget_usd:g}, {self.timeout_s:g} s",
            "System prompt": SYSTEM_PROMPT,
        }

    def _arguments(self, task: Task) -> list[str]:
        """Return the command line that asks one question.

        Args:
            task: The task.

        Returns:
            The arguments, starting with the executable.
        """
        server = _server(task.scenario)
        return [
            *(self.command, "-p", task.prompt),
            *("--model", self.model),
            *("--effort", self.effort),
            *("--system-prompt", SYSTEM_PROMPT),
            *("--output-format", "stream-json", "--verbose"),
            *("--json-schema", json.dumps(task.answer_schema)),
            *("--mcp-config", json.dumps({"mcpServers": {"neuroclamp": server}})),
            "--strict-mcp-config",
            *("--tools", ""),
            *("--allowedTools", "mcp__neuroclamp"),
            *("--permission-prompts", "none"),
            *("--setting-sources", ""),
            "--disable-slash-commands",
            "--no-session-persistence",
            *("--max-budget-usd", str(self.max_budget_usd)),
        ]

    def cancel(self) -> None:
        """Stop the questions being answered and refuse new ones."""
        self._canceled.set()

    def _run(self, task: Task) -> tuple[str, str, bool]:
        """Run Claude Code until it ends, is canceled or runs out of time.

        Args:
            task: The task.

        Returns:
            Its standard output, its error output, and whether it was stopped.
        """
        deadline = time.monotonic() + self.timeout_s
        stopped = False
        with (
            tempfile.TemporaryDirectory(prefix="neuroclamp-eval-") as directory,
            subprocess.Popen(
                self._arguments(task),
                cwd=directory,
                env=_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # Its own process group, so that the MCP server stops with it.
                start_new_session=True,
            ) as process,
        ):
            try:
                while True:
                    try:
                        output, errors = process.communicate(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        if self._canceled.is_set() or time.monotonic() > deadline:
                            stopped = True
                            break
                if stopped:
                    os.killpg(process.pid, signal.SIGKILL)
                    try:
                        output, errors = process.communicate(timeout=5)
                    except subprocess.TimeoutExpired as expired:
                        # A process outside the group still holds the pipes.
                        output, errors = expired.stdout, expired.stderr
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                raise
        return (
            (output or b"").decode("utf-8", errors="replace"),
            (errors or b"").decode("utf-8", errors="replace"),
            stopped,
        )

    def ask(self, task: Task) -> Reply:
        """Answer one question in a new Claude Code session.

        Args:
            task: The task.

        Returns:
            The reply. Running out of time counts as running out of budget,
            unless the model API held up the run.
        """
        if self._canceled.is_set():
            return _failure("canceled")
        start = time.monotonic()
        try:
            output, errors, stopped = self._run(task)
            # Only newlines separate events; splitlines() has other separators.
            lines = output.split("\n")
            events = _events(lines)
            reply = parse_stream(lines)
        except OSError as error:
            return _failure(f"cannot run {self.command}: {error}")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            return _failure(f"cannot read the output of Claude Code: {error!r}")
        reply = replace(reply, duration_s=time.monotonic() - start)
        finished = any(event.get("type") == "result" for event in events)
        if stopped and not finished and not _setup_problem(events):
            if self._canceled.is_set():
                return replace(reply, detail="canceled")
            detail = f"no answer within {self.timeout_s:g} s"
            if _waiting_for_api(events):
                return replace(reply, detail=f"{detail}: the model API did not reply")
            return replace(reply, status=Status.BUDGET_EXHAUSTED, detail=detail)
        if reply.status is Status.INFRASTRUCTURE_ERROR and errors.strip():
            detail = f"{reply.detail} ({_redact(errors.strip())[-500:]})"
            return replace(reply, detail=detail)
        return reply
