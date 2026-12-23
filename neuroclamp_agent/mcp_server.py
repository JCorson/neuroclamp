"""Model Context Protocol server that exposes the agent tools.

``neuroclamp mcp`` runs it over stdio. Tool names, descriptions and input
schemas come from the functions in :mod:`neuroclamp_agent.tools`, so a tool is
defined in one place only.

This module needs the ``agent`` extra. The package does not import it, so the
tool functions work without the extra.
"""

import functools
import inspect
import json
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.tools import Tool
from mcp.types import CallToolResult, TextContent

from . import tools
from .results import ToolError, to_jsonable
from .tools.simulation import _simulator_version

_INSTRUCTIONS = """\
Run patch-clamp experiments on simulated neurons. List the neuron and protocol \
presets, run a current-clamp or voltage-clamp protocol, then pass the returned \
run_id to the analysis tools. Units are in each result's "units" block. The \
server keeps a limited number of recent runs; if a run_id is unknown, run the \
protocol again. When a run does not suit an analysis, the error lists protocol \
presets that do in suggested_protocol_presets."""


def _as_mcp_tool(tool: Callable[..., Any]) -> Tool:
    """Adapt an agent tool function to an MCP tool.

    The result is sent as one JSON text block built by
    :func:`~neuroclamp_agent.results.to_jsonable`, which adds the units and
    turns NaN and infinite values into ``null``. A
    :class:`~neuroclamp_agent.results.ToolError` is sent the same way, marked as
    an error, so its accepted names and suggested presets reach the model.

    Args:
        tool: A function from :mod:`neuroclamp_agent.tools`.

    Returns:
        The MCP tool.
    """

    @functools.wraps(tool)
    def call(**arguments: Any) -> CallToolResult:
        """Run the tool and wrap its result.

        Args:
            **arguments: The tool's arguments, already validated.

        Returns:
            The result as JSON text.
        """
        result = tool(**arguments)
        text = json.dumps(to_jsonable(result), ensure_ascii=False, allow_nan=False)
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            is_error=isinstance(result, ToolError),
        )

    # The SDK reads the input schema from the signature. The return annotation
    # tells it that the result needs no conversion or output schema.
    signature = inspect.signature(tool).replace(return_annotation=CallToolResult)
    setattr(call, "__signature__", signature)
    mcp_tool = Tool.from_function(call, description=inspect.getdoc(tool))

    # The SDK drops arguments it does not know. A misspelled stimulus parameter
    # would then run a different experiment from the one asked for, so unknown
    # arguments are errors.
    arguments_model = mcp_tool.fn_metadata.arg_model
    arguments_model.model_config["extra"] = "forbid"
    arguments_model.model_rebuild(force=True)
    mcp_tool.parameters["additionalProperties"] = False
    return mcp_tool


def create_server() -> MCPServer:
    """Build a server that offers every agent tool.

    Runs are stored in the process-wide registry, which drops the oldest ones
    when it is full, so they last as long as the server process at most.

    Returns:
        The server, not yet running.
    """
    return MCPServer(
        "neuroclamp",
        version=_simulator_version(),
        instructions=_INSTRUCTIONS,
        tools=[_as_mcp_tool(getattr(tools, name)) for name in tools.__all__],
        log_level=None,
    )
