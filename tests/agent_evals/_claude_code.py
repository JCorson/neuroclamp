"""Eval target: headless Claude Code driving the ``neuroclamp`` MCP server.

Claude Code runs in an empty directory outside the repository, with a fixed
system prompt, no settings files, and no tools besides those of the MCP server
of this checkout. The model therefore cannot read the ground truth, and
results depend as little as possible on the Claude Code version.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ._model import (
    ANSWER_SCHEMA,
    SIMULATION_TOOLS,
    Answer,
    Reply,
    Status,
    ToolCall,
    Usage,
)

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


def _server_command() -> Path:
    """Return the ``neuroclamp`` command of the running environment.

    Returns:
        The path of the script beside the Python interpreter.
    """
    return Path(sys.executable).with_name("neuroclamp")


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
    others = [
        tool
        for tool in event.get("tools", [])
        if tool != _ANSWER_TOOL and not tool.startswith(_TOOL_PREFIX)
    ]
    return f"the agent was offered other tools: {others}" if others else ""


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
        problem = f"{subtype}: {result.get('errors') or result.get('result') or ''}"
    elif (output := result.get("structured_output")) is None:
        status, problem = Status.NO_ANSWER, "no structured answer"
    else:
        status = Status.ANSWERED
        value = output["value"]
        answer = Answer(
            prose=output["prose"],
            value=None if value is None else float(value),
            units=output["units"],
            label=output["label"],
        )
    return Reply(
        status=status,
        answer=answer,
        tool_calls=_tool_calls(events),
        usage=None if result is None else _usage(result),
        duration_s=0.0,
        detail=problem,
    )


@dataclass(frozen=True)
class ClaudeCodeTarget:
    """Claude Code with the ``neuroclamp`` MCP server.

    It uses the login of the ``claude`` command, so questions count against
    that account.

    Attributes:
        model: Full ID of the model.
        max_budget_usd: Limit for one question, at API prices.
        timeout_s: Wall-clock limit for one question in seconds.
        command: The Claude Code executable.
    """

    model: str
    max_budget_usd: float = 1.0
    timeout_s: float = 600.0
    command: str = "claude"

    @property
    def name(self) -> str:
        """Short name of this kind of agent."""
        return "claude-code"

    def _read(self, *arguments: str) -> str:
        """Run a quick Claude Code subcommand.

        Args:
            *arguments: Its arguments.

        Returns:
            Its standard output.
        """
        return subprocess.run(
            [self.command, *arguments],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        ).stdout.strip()

    def _login(self) -> Mapping[str, Any]:
        """Return the login state of Claude Code.

        Returns:
            The output of ``claude auth status``, or an empty mapping if it
            cannot be read.
        """
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(self._read("auth", "status"))
        return {}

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
        return {
            "Claude Code": self._read("--version"),
            "Login": str(self._login().get("authMethod", "unknown")),
            "Limits per question": f"${self.max_budget_usd:g}, {self.timeout_s:g} s",
            "System prompt": SYSTEM_PROMPT,
        }

    def _arguments(self, prompt: str) -> list[str]:
        """Return the command line that asks one question.

        Args:
            prompt: The question.

        Returns:
            The arguments, starting with the executable.
        """
        server = {"command": str(_server_command()), "args": ["mcp"]}
        return [
            *(self.command, "-p", prompt),
            *("--model", self.model),
            *("--system-prompt", SYSTEM_PROMPT),
            *("--output-format", "stream-json", "--verbose"),
            *("--json-schema", json.dumps(ANSWER_SCHEMA)),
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

    def ask(self, prompt: str) -> Reply:
        """Answer one question in a new Claude Code session.

        Args:
            prompt: The question.

        Returns:
            The reply. Running out of time counts as running out of budget.
        """
        start = time.monotonic()
        timed_out = False
        with tempfile.TemporaryDirectory(prefix="neuroclamp-eval-") as directory:
            # A new session makes a process group, so that a timeout also stops
            # the MCP server.
            with subprocess.Popen(
                self._arguments(prompt),
                cwd=directory,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                start_new_session=True,
            ) as process:
                try:
                    output, errors = process.communicate(timeout=self.timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(process.pid, signal.SIGKILL)
                    output, errors = process.communicate()
        reply = replace(
            parse_stream(output.splitlines()), duration_s=time.monotonic() - start
        )
        if timed_out:
            # A run that had its tools was too slow; one that did not is broken.
            started = not _setup_problem(_events(output.splitlines()))
            return replace(
                reply,
                status=Status.BUDGET_EXHAUSTED
                if started
                else Status.INFRASTRUCTURE_ERROR,
                answer=None,
                detail=f"no answer within {self.timeout_s:g} s",
            )
        if reply.status is Status.INFRASTRUCTURE_ERROR and errors.strip():
            return replace(reply, detail=f"{reply.detail} ({errors.strip()[-500:]})")
        return reply
