"""Tools that let an agent run experiments on neuroclamp neuron models.

The package depends only on :mod:`neuroclamp`. Its tools are plain typed
functions whose results convert to JSON, so that a protocol server or an agent
loop can expose them without further adaptation.
"""

from .registry import RunRecord, RunRegistry, default_registry
from .results import (
    AnalysisReport,
    FICurveReport,
    FitReport,
    RunSummary,
    TargetReport,
    ToolError,
    TraceSignal,
    TraceSummary,
    to_jsonable,
)
from .tools import (
    ap_metrics,
    burst_metrics,
    check_targets,
    describe_preset,
    describe_protocol_preset,
    fi_curve,
    fit_parameters,
    gv_curve,
    hyperpolarization,
    impedance,
    inactivation,
    iv_curve,
    list_presets,
    list_protocol_presets,
    membrane_test,
    run_current_clamp,
    run_voltage_clamp,
    sfa,
    tau_v,
    trace_summary,
)

__all__ = [
    "AnalysisReport",
    "FICurveReport",
    "FitReport",
    "RunRecord",
    "RunRegistry",
    "RunSummary",
    "TargetReport",
    "ToolError",
    "TraceSignal",
    "TraceSummary",
    "ap_metrics",
    "burst_metrics",
    "check_targets",
    "default_registry",
    "describe_preset",
    "describe_protocol_preset",
    "fi_curve",
    "fit_parameters",
    "gv_curve",
    "hyperpolarization",
    "impedance",
    "inactivation",
    "iv_curve",
    "list_presets",
    "list_protocol_presets",
    "membrane_test",
    "run_current_clamp",
    "run_voltage_clamp",
    "sfa",
    "tau_v",
    "trace_summary",
    "to_jsonable",
]
