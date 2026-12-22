"""Tests that every agent tool's signature and docstring can describe it to a model.

A protocol server builds each tool's description and input schema from its
docstring and type hints, so both must be complete.
"""

import inspect
import typing
from collections.abc import Callable
from typing import Any

import pytest

from neuroclamp_agent import ToolError, tools

_TOOLS: list[Callable[..., Any]] = [getattr(tools, name) for name in tools.__all__]


@pytest.mark.parametrize("tool", _TOOLS, ids=lambda tool: tool.__name__)
def test_tool_annotates_every_parameter_and_can_return_an_error(
    tool: Callable[..., Any],
) -> None:
    """Every parameter is typed, and a tool with arguments can return an error.

    Args:
        tool: An agent tool.
    """
    hints = typing.get_type_hints(tool)
    parameters = inspect.signature(tool).parameters
    for name in parameters:
        assert name in hints, name
    assert "return" in hints
    if parameters:
        assert ToolError in typing.get_args(hints["return"])


@pytest.mark.parametrize("tool", _TOOLS, ids=lambda tool: tool.__name__)
def test_tool_docstring_documents_every_parameter_and_the_result(
    tool: Callable[..., Any],
) -> None:
    """The docstring has a summary, an ``Args`` entry per parameter and ``Returns``.

    Args:
        tool: An agent tool.
    """
    doc = inspect.getdoc(tool)
    assert doc
    summary, _, body = doc.partition("\n")
    assert summary.endswith(".")
    parameters = inspect.signature(tool).parameters
    if parameters:
        args = body.split("Args:", 1)[1].split("Returns:", 1)[0]
        for name in parameters:
            assert f"\n    {name}:" in "\n" + args, name
    assert "Returns:" in body
