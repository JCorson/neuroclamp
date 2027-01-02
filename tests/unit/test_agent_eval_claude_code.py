"""Tests for the Claude Code eval target. None of them calls a model."""

import json
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from neuroclamp.constants import CORTICAL_PYRAMIDAL
from tests.agent_evals import _claude_code
from tests.agent_evals._claude_code import ClaudeCodeTarget, parse_stream
from tests.agent_evals._model import (
    ANSWER_SCHEMA,
    FIT_ANSWER_SCHEMA,
    Answer,
    FitAnswer,
    Status,
    Task,
    ToolCall,
    Usage,
)
from tests.agent_evals._scenario import Scenario

_TOOLS = ["StructuredOutput", "mcp__neuroclamp__ap_metrics"]
_OUTPUT = {"prose": "It is 2.3.", "value": 2, "units": "ms", "label": None}


def _task(prompt: str) -> Task:
    """Return a task without a scenario."""
    return Task(prompt, ANSWER_SCHEMA)


def _init(status: str = "connected", tools: list[str] | None = None) -> dict[str, Any]:
    """Return the event that starts a session."""
    return {
        "type": "system",
        "subtype": "init",
        "tools": _TOOLS if tools is None else tools,
        "mcp_servers": [{"name": "neuroclamp", "status": status}],
    }


def _call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Return the event of a tool call."""
    block = {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
    return {"type": "assistant", "message": {"content": [block]}}


def _tool_result(call_id: str, content: object, **extra: object) -> dict[str, Any]:
    """Return the event of a tool result."""
    block = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    return {"type": "user", "message": {"content": [block | extra]}}


def _result(**changes: object) -> dict[str, Any]:
    """Return the event that ends a session."""
    usage = {
        "inputTokens": 10,
        "outputTokens": 20,
        "cacheReadInputTokens": 300,
        "cacheCreationInputTokens": 40,
    }
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "api_error_status": None,
        "structured_output": _OUTPUT,
        "modelUsage": {"model-a": usage, "model-b": usage},
        "total_cost_usd": 0.5,
    } | changes


def _lines(*events: dict[str, Any]) -> list[str]:
    """Return events as lines of output."""
    return [json.dumps(event) for event in events]


def test_parse_stream_reads_answer_calls_and_usage() -> None:
    """A complete session gives the answer, the server's tool calls and usage."""
    run_result = [{"type": "text", "text": json.dumps({"sweep_count": 7})}]
    reply = parse_stream(
        _lines(
            _init(),
            {"type": "rate_limit_event"},
            _call("1", "mcp__neuroclamp__run_current_clamp", {"preset": "TRN"}),
            _tool_result("1", run_result),
            _call("2", "mcp__neuroclamp__run_voltage_clamp", {}),
            _tool_result("2", '{"error": "unknown preset"}', is_error=True),
            _call("3", "mcp__neuroclamp__ap_metrics", {"run_id": "r"}),
            _tool_result("3", run_result),
            _call("4", "StructuredOutput", _OUTPUT),
            _tool_result("4", "Structured output provided successfully"),
            _result(),
        )
    )
    assert reply.status is Status.ANSWERED
    assert reply.answer == Answer("It is 2.3.", 2.0, "ms", None)
    assert reply.tool_calls == (
        ToolCall("run_current_clamp", {"preset": "TRN"}, ok=True, sweeps=7),
        ToolCall("run_voltage_clamp", {}, ok=False),
        ToolCall("ap_metrics", {"run_id": "r"}, ok=True),
    )
    assert reply.usage == Usage(20, 40, 600, 80, cost_usd=0.5)


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({"structured_output": None}, Status.NO_ANSWER),
        (
            {"subtype": "error_max_structured_output_retries", "is_error": True},
            Status.NO_ANSWER,
        ),
        (
            {"subtype": "error_max_budget_usd", "is_error": True},
            Status.BUDGET_EXHAUSTED,
        ),
        (
            {"subtype": "error_during_execution", "is_error": True},
            Status.INFRASTRUCTURE_ERROR,
        ),
        ({"is_error": True, "result": "Not logged in"}, Status.INFRASTRUCTURE_ERROR),
        ({"is_error": True, "api_error_status": 429}, Status.INFRASTRUCTURE_ERROR),
    ],
)
def test_parse_stream_classifies_sessions_without_an_answer(
    changes: dict[str, object], status: Status
) -> None:
    """Only the agent's own failures are held against it."""
    reply = parse_stream(_lines(_init(), _result(**changes)))
    assert reply.status is status
    assert reply.answer is None
    assert reply.detail
    assert reply.usage is not None


@pytest.mark.parametrize(
    ("init", "detail"),
    [
        (_init(status="failed"), "failed"),
        (_init(tools=[*_TOOLS, "Bash"]), "Bash"),
        (_init(tools=[*_TOOLS, "mcp__other__read"]), "mcp__other__read"),
        (_init(tools=["StructuredOutput"]), "no tools"),
    ],
)
def test_parse_stream_rejects_an_unintended_setup(
    init: dict[str, Any], detail: str
) -> None:
    """An answer given without the server, or with other tools, is not scored."""
    reply = parse_stream(_lines(init, _result()))
    assert reply.status is Status.INFRASTRUCTURE_ERROR
    assert reply.answer is None
    assert detail in reply.detail


def test_parse_stream_handles_cut_off_output() -> None:
    """Output that ends early is an infrastructure error and keeps its calls."""
    call = _call("1", "mcp__neuroclamp__ap_metrics", {})
    reply = parse_stream([*_lines(_init(), call), '{"type": "resu'])
    assert reply.status is Status.INFRASTRUCTURE_ERROR
    assert reply.tool_calls == (ToolCall("ap_metrics", {}, ok=False),)
    assert reply.usage is None
    assert parse_stream([]).status is Status.INFRASTRUCTURE_ERROR


def _fake_claude(directory: Path, body: str) -> str:
    """Write an executable that stands in for Claude Code.

    Args:
        directory: Where to write it.
        body: Python code, in which ``emit(event)`` prints an event.

    Returns:
        The path of the executable.
    """
    path = directory / "claude"
    preamble = "import json, os, subprocess, sys, time\n"
    emit = "def emit(event): print(json.dumps(event), flush=True)\n"
    path.write_text(f"#!{sys.executable}\n{preamble}{emit}{textwrap.dedent(body)}")
    path.chmod(0o755)
    return str(path)


def test_ask_runs_in_an_empty_directory_with_only_the_server(tmp_path: Path) -> None:
    """The model gets the prompt but no files, settings or built-in tools."""
    record = tmp_path / "record.json"
    command = _fake_claude(
        tmp_path,
        f"""
        seen = [sys.argv[1:], os.getcwd(), os.listdir()]
        json.dump(seen, open({str(record)!r}, "w"))
        emit({_init()!r})
        emit({_result()!r})
        """,
    )
    reply = ClaudeCodeTarget("model-1", command=command).ask(_task("How much?"))
    assert reply.status is Status.ANSWERED
    assert reply.duration_s > 0

    arguments, directory, files = json.loads(record.read_text())
    options = dict(zip(arguments, arguments[1:]))
    assert options["-p"] == "How much?"
    assert options["--model"] == "model-1"
    assert options["--tools"] == options["--setting-sources"] == ""
    assert "--strict-mcp-config" in arguments
    assert files == []
    repository = Path(__file__).parents[2]
    assert not Path(directory).is_relative_to(repository)


def test_ask_offers_the_scenario_and_its_answer_form(tmp_path: Path) -> None:
    """A task with a scenario starts a server that is given this scenario."""
    record = tmp_path / "record.json"
    output = {
        "prose": "Less Ih.",
        "reachable": True,
        "conductances": [{"name": "g_h", "value": 1}],
    }
    command = _fake_claude(
        tmp_path,
        f"""
        json.dump(sys.argv[1:], open({str(record)!r}, "w"))
        emit({_init()!r})
        emit({_result(structured_output=output)!r})
        """,
    )
    scenario = Scenario(CORTICAL_PYRAMIDAL, {"g_h": 6.0}, {"sag_ratio": (0.2, 0.05)})
    task = Task("Fit it.", FIT_ANSWER_SCHEMA, scenario)
    reply = ClaudeCodeTarget("m", command=command).ask(task)
    assert reply.answer == FitAnswer("Less Ih.", True, {"g_h": 1.0})

    arguments = json.loads(record.read_text())
    options = dict(zip(arguments, arguments[1:]))
    assert json.loads(options["--json-schema"]) == FIT_ANSWER_SCHEMA
    server = json.loads(options["--mcp-config"])["mcpServers"]["neuroclamp"]
    assert Scenario.from_json(server["args"][-1]) == scenario


def _is_running(pid: int) -> bool:
    """Return whether a process exists and is not a zombie."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_ask_stops_the_whole_process_group_on_timeout(tmp_path: Path) -> None:
    """A slow answer ends at the limit, together with the processes it started."""
    pid_file = tmp_path / "pid"
    command = _fake_claude(
        tmp_path,
        f"""
        emit({_init()!r})
        emit({_call("1", "mcp__neuroclamp__ap_metrics", {})!r})
        child = subprocess.Popen(["sleep", "30"])
        open({str(pid_file)!r}, "w").write(str(child.pid))
        child.wait()
        """,
    )
    start = time.monotonic()
    reply = ClaudeCodeTarget("m", timeout_s=2.0, command=command).ask(_task("?"))
    assert time.monotonic() - start < 15.0
    assert reply.status is Status.BUDGET_EXHAUSTED
    assert "2 s" in reply.detail
    time.sleep(0.2)
    assert not _is_running(int(pid_file.read_text()))


@pytest.mark.parametrize(
    ("events", "status"),
    [
        ([], Status.INFRASTRUCTURE_ERROR),
        ([_init()], Status.INFRASTRUCTURE_ERROR),
        (
            [
                _init(),
                _call("1", "mcp__neuroclamp__ap_metrics", {}),
                {"type": "system", "subtype": "api_retry"},
            ],
            Status.INFRASTRUCTURE_ERROR,
        ),
        ([_init(), _result()], Status.ANSWERED),
    ],
    ids=["no-session", "no-reply", "retrying", "finished"],
)
def test_ask_blames_the_agent_only_for_its_own_timeouts(
    tmp_path: Path, events: list[dict[str, Any]], status: Status
) -> None:
    """Waiting for the API is not the agent's fault, and a result is kept."""
    body = "\n".join([*(f"emit({event!r})" for event in events), "time.sleep(30)"])
    target = ClaudeCodeTarget("m", timeout_s=1.0, command=_fake_claude(tmp_path, body))
    assert target.ask(_task("?")).status is status


def test_ask_can_be_canceled(tmp_path: Path) -> None:
    """Canceling stops a running question and refuses the next one."""
    command = _fake_claude(tmp_path, f"emit({_init()!r})\ntime.sleep(30)")
    target = ClaudeCodeTarget("m", command=command)
    threading.Timer(1.0, target.cancel).start()
    start = time.monotonic()
    reply = target.ask(_task("?"))
    assert time.monotonic() - start < 15.0
    assert (reply.status, reply.detail) == (Status.INFRASTRUCTURE_ERROR, "canceled")
    assert target.ask(_task("?")).detail == "canceled"


@pytest.mark.parametrize(
    "body",
    [
        "sys.stdout.buffer.write(b'\\xff\\xfe')",
        f"emit({_init()!r}); emit({_result(modelUsage={'m': {}})!r})",
        f"emit({_init()!r}); emit({_result(structured_output={'value': 1})!r})",
        "emit({'type': 'assistant', 'message': {'content': None}})",
    ],
    ids=["not-utf-8", "partial-usage", "partial-answer", "no-content"],
)
def test_ask_reports_malformed_output_instead_of_raising(
    tmp_path: Path, body: str
) -> None:
    """Output of an unexpected form does not end the whole eval run."""
    target = ClaudeCodeTarget("m", command=_fake_claude(tmp_path, body))
    assert target.ask(_task("?")).status is Status.INFRASTRUCTURE_ERROR


def test_ask_ignores_undecodable_error_output(tmp_path: Path) -> None:
    """Noise on the error stream does not discard a good answer."""
    body = f"""
        sys.stderr.buffer.write(b"\\xff")
        emit({_init()!r})
        emit({_result()!r})
        """
    target = ClaudeCodeTarget("m", command=_fake_claude(tmp_path, body))
    assert target.ask(_task("?")).status is Status.ANSWERED


def test_ask_reports_a_missing_command(tmp_path: Path) -> None:
    """A command that is not there is an infrastructure error."""
    reply = ClaudeCodeTarget("m", command=str(tmp_path / "missing")).ask(_task("?"))
    assert reply.status is Status.INFRASTRUCTURE_ERROR
    assert "cannot run" in reply.detail


def test_ask_does_not_pass_on_settings_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Variables that change results are dropped; those for the login stay."""
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "low")
    monkeypatch.setenv("MAX_THINKING_TOKENS", "0")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/config")
    record = tmp_path / "environment.json"
    body = f"json.dump([dict(os.environ), sys.argv], open({str(record)!r}, 'w'))"
    ClaudeCodeTarget("m", command=_fake_claude(tmp_path, body)).ask(_task("?"))
    environment, arguments = json.loads(record.read_text())
    assert "CLAUDE_CODE_EFFORT_LEVEL" not in environment
    assert "MAX_THINKING_TOKENS" not in environment
    assert environment["CLAUDE_CONFIG_DIR"] == "/config"
    assert arguments[arguments.index("--effort") + 1] == "medium"


def test_parse_stream_counts_a_refusal_as_no_answer() -> None:
    """A model that declines to answer has failed the question."""
    refusal = {"type": "system", "subtype": "model_refusal_no_fallback"}
    reply = parse_stream(_lines(_init(), refusal, _result(is_error=True)))
    assert reply.status is Status.NO_ANSWER


def test_parse_stream_removes_email_addresses() -> None:
    """The account's address, which the model can see, stays out of reports."""
    output = _OUTPUT | {"prose": "Asked by first.last+x@mail.example.org."}
    reply = parse_stream(_lines(_init(), _result(structured_output=output)))
    assert reply.answer is not None
    assert reply.answer.prose == "Asked by <email>."


def test_ask_reports_a_client_that_fails_to_start(tmp_path: Path) -> None:
    """The error output of a failed start reaches the report."""
    command = _fake_claude(tmp_path, 'sys.exit("unknown option")')
    reply = ClaudeCodeTarget("m", command=command).ask(_task("?"))
    assert reply.status is Status.INFRASTRUCTURE_ERROR
    assert "unknown option" in reply.detail


def test_unavailable_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each missing requirement is named, and a logged-in client is available."""
    server = tmp_path / "neuroclamp"
    monkeypatch.setattr(_claude_code, "_server_command", lambda: server)
    monkeypatch.setattr(_claude_code.importlib.util, "find_spec", lambda name: name)
    missing = ClaudeCodeTarget("m", command=str(tmp_path / "missing"))
    assert "not installed" in missing.unavailable_reason()

    login = tmp_path / "login.json"
    target = ClaudeCodeTarget(
        "m", command=_fake_claude(tmp_path, f"print(open({str(login)!r}).read())")
    )
    assert "agent extra" in target.unavailable_reason()
    server.touch()
    login.write_text("not JSON")
    assert "not logged in" in target.unavailable_reason()
    login.write_text('{"loggedIn": false}')
    assert "not logged in" in target.unavailable_reason()
    login.write_text('{"loggedIn": true, "authMethod": "claude.ai", "email": "a@b.c"}')
    assert target.unavailable_reason() == ""
    assert target.client_info()["Login"] == "claude.ai"
    login.write_text('{"loggedIn": true, "authMethod": "x", "apiKeySource": "KEY"}')
    assert target.client_info()["Login"] == "API key from KEY"
