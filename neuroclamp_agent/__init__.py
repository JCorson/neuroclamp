"""Tools that let an agent run experiments on neuroclamp neuron models.

The package depends only on :mod:`neuroclamp`. Its tools are plain typed
functions whose results convert to JSON, so that a protocol server or an agent
loop can expose them without further adaptation.
"""

from .registry import RunRecord, RunRegistry, default_registry
from .results import RunSummary, ToolError, to_jsonable
from .tools import (
    ap_metrics,
    burst_metrics,
    describe_preset,
    describe_protocol_preset,
    fi_curve,
    gv_curve,
    hyperpolarization,
    impedance,
    inactivation,
    iv_curve,
    list_presets,
    list_protocol_presets,
    membrane_test,
    passive_properties,
    run_current_clamp,
    run_voltage_clamp,
    sfa,
    trace_summary,
)

__all__ = [
    "RunRecord",
    "RunRegistry",
    "RunSummary",
    "ToolError",
    "ap_metrics",
    "burst_metrics",
    "default_registry",
    "describe_preset",
    "describe_protocol_preset",
    "fi_curve",
    "gv_curve",
    "hyperpolarization",
    "impedance",
    "inactivation",
    "iv_curve",
    "list_presets",
    "list_protocol_presets",
    "membrane_test",
    "passive_properties",
    "run_current_clamp",
    "run_voltage_clamp",
    "sfa",
    "to_jsonable",
    "trace_summary",
]
