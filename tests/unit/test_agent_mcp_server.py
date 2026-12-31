"""Tests for the MCP server's tool list and errors (no simulation runs)."""

import inspect
import json

import pytest

pytest.importorskip("mcp")

from mcp import Client
from mcp.types import CallToolResult, TextContent

from neuroclamp.constants import FI_CURVE, SQUID_GIANT_AXON
from neuroclamp_agent import list_presets, to_jsonable, tools
from neuroclamp_agent.mcp_server import create_server


def _text(result: CallToolResult) -> str:
    """Return the text of a result's only content block.

    Args:
        result: A tool call's result.

    Returns:
        The text.
    """
    (block,) = result.content
    assert isinstance(block, TextContent)
    return block.text


async def test_server_lists_every_tool_as_its_function_defines_it() -> None:
    """Names, descriptions and parameters match the agent tool functions."""
    async with Client(create_server()) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert sorted(listed) == sorted(tools.__all__)
    for name, tool in listed.items():
        function = getattr(tools, name)
        parameters = inspect.signature(function).parameters
        assert tool.description == inspect.getdoc(function)
        assert list(tool.input_schema["properties"]) == list(parameters)
        assert sorted(tool.input_schema.get("required", [])) == sorted(
            key for key, p in parameters.items() if p.default is inspect.Parameter.empty
        )


async def test_result_is_the_tools_json() -> None:
    """A successful call returns the JSON form of the function's result."""
    async with Client(create_server()) as client:
        result = await client.call_tool("list_presets", {})

    assert not result.is_error
    assert json.loads(_text(result)) == json.loads(
        json.dumps(to_jsonable(list_presets()))
    )


async def test_tool_error_keeps_the_accepted_names() -> None:
    """A tool's own error is marked as one and says which names are valid."""
    async with Client(create_server()) as client:
        result = await client.call_tool("describe_preset", {"name": "No such neuron"})

    assert result.is_error
    error = json.loads(_text(result))
    assert error["error"] == "unknown_preset"
    assert SQUID_GIANT_AXON in error["valid_values"]


async def test_unknown_argument_is_rejected_by_name() -> None:
    """A misspelled argument is an error instead of being ignored."""
    async with Client(create_server()) as client:
        listed = (await client.list_tools()).tools
        result = await client.call_tool(
            "run_current_clamp",
            {
                "neuron_preset": SQUID_GIANT_AXON,
                "protocol_preset": FI_CURVE,
                "stimulus_amplitude": 5,
            },
        )

    assert result.is_error
    assert "stimulus_amplitude" in _text(result)
    assert all(tool.input_schema["additionalProperties"] is False for tool in listed)
