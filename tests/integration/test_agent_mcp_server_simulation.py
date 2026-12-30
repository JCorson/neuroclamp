"""End-to-end tests of the MCP server: simulate, then analyze the stored run."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent

from neuroclamp.constants import FI_CURVE, SQUID_GIANT_AXON
from neuroclamp_agent import fi_curve, to_jsonable, tools
from neuroclamp_agent.mcp_server import create_server

_ROOT = Path(__file__).resolve().parents[2]
_FI_RUN = {
    "neuron_preset": SQUID_GIANT_AXON,
    "protocol_preset": FI_CURVE,
}


def _payload(result: CallToolResult) -> dict:
    """Decode the JSON of a successful tool call.

    Args:
        result: The tool call's result.

    Returns:
        The decoded object.
    """
    (block,) = result.content
    assert isinstance(block, TextContent)
    assert not result.is_error, block.text
    return json.loads(block.text)


async def test_analysis_tool_reads_the_run_a_simulation_tool_stored() -> None:
    """The run ID from a simulation works in a later analysis call."""
    async with Client(create_server()) as client:
        run = _payload(await client.call_tool("run_current_clamp", _FI_RUN))
        report = _payload(await client.call_tool("fi_curve", {"run_id": run["run_id"]}))

    direct = to_jsonable(fi_curve(run["run_id"]))
    assert report == json.loads(json.dumps(direct))
    assert report["units"]


async def test_project_config_starts_a_working_server() -> None:
    """The command in ``.mcp.json`` serves the tools over stdio."""
    config = json.loads((_ROOT / ".mcp.json").read_text())
    entry = config["mcpServers"]["neuroclamp"]
    # The client passes on few variables, so without this uv would follow
    # .python-version and rebuild an environment made for another Python.
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    server = StdioServerParameters(
        command=entry["command"],
        args=entry["args"],
        cwd=_ROOT,
        env={"UV_PYTHON": python},
    )
    async with Client(server) as client:
        listed = (await client.list_tools()).tools
        run = _payload(await client.call_tool("run_current_clamp", _FI_RUN))
        report = _payload(await client.call_tool("fi_curve", {"run_id": run["run_id"]}))

    assert {tool.name for tool in listed} == set(tools.__all__)
    assert report["units"]
