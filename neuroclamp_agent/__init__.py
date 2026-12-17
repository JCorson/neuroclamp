"""Tools that let an agent run experiments on neuroclamp neuron models.

The package depends only on :mod:`neuroclamp`. Its tools are plain typed
functions whose results convert to JSON, so that a protocol server or an agent
loop can expose them without further adaptation.
"""

from .registry import RunRecord, RunRegistry, default_registry
from .results import RunSummary, ToolError, to_jsonable
from .tools import (
    describe_preset,
    describe_protocol_preset,
    list_presets,
    list_protocol_presets,
    run_current_clamp,
    run_voltage_clamp,
)

__all__ = [
    "RunRecord",
    "RunRegistry",
    "RunSummary",
    "ToolError",
    "default_registry",
    "describe_preset",
    "describe_protocol_preset",
    "list_presets",
    "list_protocol_presets",
    "run_current_clamp",
    "run_voltage_clamp",
    "to_jsonable",
]
