"""Tools that measure the currents of a stored voltage-clamp run.

Each tool analyzes one run from the registry by its ID, checks that the run is
the protocol the analysis needs, and returns compact measurements with units in
the field names.  Currents are the total ionic current of the model.
"""

from neuroclamp import IVAnalysisResult, analyze_iv, carries_sodium, compute_gv
from neuroclamp.analysis import compute_inactivation
from neuroclamp.constants import (
    INACTIVATION_PROTOCOL,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    STEADY_STATE_INACTIVATION,
)

from .._runs import (
    check_flag,
    finite,
    guarded,
    incompatible,
    load_run,
    require_step_length,
    require_voltage_clamp,
    stimulus_window_ms,
)
from ..registry import RunRecord
from ..results import (
    GVCurveResult,
    GVPointResult,
    InactivationPointResult,
    InactivationResult,
    IVCurveResult,
    IVPointResult,
    ToolError,
)


def _iv(record: RunRecord) -> IVAnalysisResult | ToolError:
    """Run the I-V analysis on every sweep of a voltage-clamp run.

    The window is the stimulus, which in a two-pulse inactivation run is the
    test pulse, and the levels are the swept voltages.

    Args:
        record: The run.

    Returns:
        The analysis, or the error it raised.
    """
    start, end = stimulus_window_ms(record)
    levels = [float(sweep.stimulus or 0.0) for sweep in record.summary.sweeps]
    return guarded(
        lambda: analyze_iv(
            record.results[0]["time"],
            [result["Itotal"] for result in record.results],
            levels,
            start,
            end,
        )
    )


def _require_step_family(
    record: RunRecord, analysis: str, *protocol_presets: str
) -> ToolError | None:
    """Check that a run is a voltage-clamp Step family.

    Args:
        record: The run.
        analysis: Name of the analysis, used in the message.
        *protocol_presets: Protocol presets the analysis accepts.

    Returns:
        ``None`` for a Step family of at least two sweeps, otherwise the
        error.
    """
    error = require_voltage_clamp(record, analysis, *protocol_presets)
    if error is not None:
        return error
    summary = record.summary
    spec = summary.spec
    if spec.protocol_type == INACTIVATION_PROTOCOL:
        return incompatible(
            f"Run {summary.run_id!r} is a two-pulse inactivation run, whose swept "
            "voltage is the prepulse, not the step.  Use the inactivation tool "
            f"for it, or run run_voltage_clamp with protocol_preset "
            f"{protocol_presets[0]!r}.",
            *protocol_presets,
        )
    if spec.protocol_type != "Step" or summary.sweep_count < 2:
        return incompatible(
            f"{analysis} needs a voltage-clamp Step family of at least two "
            f"sweeps, but run {summary.run_id!r} is a {spec.protocol_type} of "
            f"{summary.sweep_count} sweep(s).  Run run_voltage_clamp with "
            f"protocol_preset {protocol_presets[0]!r}.",
            *protocol_presets,
        )
    return require_step_length(record, analysis, *protocol_presets)


def _total_current_note(record: RunRecord, remedy: str) -> list[str]:
    """Warn when channels other than Na⁺ add to the measured current.

    Args:
        record: The run.
        remedy: How to remove the other currents, ending in a full stop.
            ``{override}`` in it is replaced by the override key of the
            first of them, such as ``g_K``.

    Returns:
        A note naming the other active channels, or no note.
    """
    others = [
        ch.name
        for ch in record.neuron.channels
        if ch.g_max > 0 and not carries_sodium(ch)
    ]
    if not others:
        return []
    remedy = remedy.replace("{override}", f"g_{others[0]}")
    return [
        f"The current includes {', '.join(others)}, which are not blocked; {remedy}"
    ]


def iv_curve(run_id: str) -> IVCurveResult | ToolError:
    """Measure the current-voltage (I-V) curve of a voltage-step family.

    For each step the peak inward, peak outward and steady-state total ionic
    current are measured during the step.

    Args:
        run_id: ID of a voltage-clamp Step family with at least two sweeps,
            such as a run of the 'I-V Curve' protocol preset.

    Returns:
        The largest inward current and its voltage, and one point per step;
        or an ``incompatible_run`` error naming the protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = _require_step_family(record, "An I-V curve", IV_CURVE)
    if error is not None:
        return error
    analysis = _iv(record)
    if isinstance(analysis, ToolError):
        return analysis

    inward = min(analysis.points, key=lambda p: p.peak_inward_current)
    has_inward = inward.peak_inward_current < 0
    start, end = stimulus_window_ms(record)
    return IVCurveResult(
        run_id=run_id,
        stimulus_start_ms=start,
        stimulus_end_ms=end,
        largest_inward_current_ua_per_cm2=finite(inward.peak_inward_current)
        if has_inward
        else None,
        voltage_at_largest_inward_mv=float(inward.voltage_step) if has_inward else None,
        points=tuple(
            IVPointResult(
                voltage_mv=float(p.voltage_step),
                peak_inward_current_ua_per_cm2=float(p.peak_inward_current),
                peak_outward_current_ua_per_cm2=float(p.peak_outward_current),
                steady_state_current_ua_per_cm2=float(p.steady_state_current),
            )
            for p in analysis.points
        ),
        notes=tuple(record.summary.notes),
    )


def gv_curve(run_id: str, per_sweep: bool = False) -> GVCurveResult | ToolError:
    """Measure the Na⁺ activation curve (conductance against voltage).

    The chord conductance ``g = I_peak / (V - E_Na)`` of each step is
    normalized and fitted with a Boltzmann curve.  The current is the total
    current, so other channels distort it unless the protocol blocks them, as
    the 'Na+ Channel Activation' preset does.

    Args:
        run_id: ID of a voltage-clamp Step family with at least two sweeps,
            such as a run of the 'Na+ Channel Activation' preset.
        per_sweep: Also return the conductance at each step.

    Returns:
        The half-activation voltage and slope factor of the fit, and the
        largest conductance; or an error, such as ``incompatible_run`` naming
        the protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = _require_step_family(
        record, "A G-V curve", NA_CHANNEL_ACTIVATION
    ) or check_flag("per_sweep", per_sweep)
    if error is not None:
        return error
    neuron = record.neuron
    channel = next(
        (
            ch
            for ch in neuron.channels
            if carries_sodium(ch) and ch.gating_variables and ch.g_max > 0
        ),
        None,
    )
    if channel is None:
        return ToolError(
            "analysis_failed",
            f"The neuron of run {run_id!r} has no voltage-gated Na⁺ channel "
            "with a nonzero conductance.",
        )
    analysis = _iv(record)
    if isinstance(analysis, ToolError):
        return analysis
    reversal = float(channel.reversal_potential(neuron))
    gv = guarded(lambda: compute_gv(analysis, reversal))
    if isinstance(gv, ToolError):
        return gv
    if not gv.points:
        return ToolError(
            "analysis_failed",
            f"Fewer than two steps of run {run_id!r} drew inward current more "
            f"than 5 mV from E_Na ({reversal:.1f} mV), so there is no curve to "
            "fit.  Step from below threshold to above it, as the 'Na+ Channel "
            "Activation' preset does.",
        )

    fit = gv.boltzmann
    return GVCurveResult(
        run_id=run_id,
        sodium_channel=channel.name,
        reversal_potential_mv=reversal,
        max_conductance_ms_per_cm2=float(max(p.conductance for p in gv.points)),
        fit_converged=fit.converged,
        v_half_mv=finite(fit.v_half) if fit.converged else None,
        slope_factor_mv=finite(fit.k) if fit.converged else None,
        point_count=len(gv.points),
        per_sweep=tuple(
            GVPointResult(
                voltage_mv=float(p.voltage_step),
                conductance_ms_per_cm2=float(p.conductance),
                g_normalized=float(p.g_normalized),
            )
            for p in gv.points
        )
        if per_sweep
        else None,
        notes=(
            *record.summary.notes,
            *_total_current_note(
                record,
                "the 'Na+ Channel Activation' preset blocks every channel that "
                "does not carry Na⁺.",
            ),
        ),
    )


def inactivation(
    run_id: str, per_sweep: bool = False
) -> InactivationResult | ToolError:
    """Measure steady-state inactivation (h∞) from a two-pulse protocol.

    Each sweep holds a conditioning prepulse and then steps to a fixed test
    pulse; the peak inward current of the test pulse, relative to the largest
    one, is the fraction of channels still available after that prepulse.  A
    decreasing Boltzmann curve is fitted to it.

    Args:
        run_id: ID of a voltage-clamp Inactivation run, such as a run of the
            'Steady-State Inactivation' preset.
        per_sweep: Also return the availability after each prepulse.

    Returns:
        The half-inactivation voltage and slope factor of the fit; or an
        error, such as ``incompatible_run`` naming the protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = require_voltage_clamp(
        record, "Steady-state inactivation", STEADY_STATE_INACTIVATION
    ) or check_flag("per_sweep", per_sweep)
    if error is not None:
        return error
    spec = record.summary.spec
    if spec.protocol_type != INACTIVATION_PROTOCOL:
        return incompatible(
            "Steady-state inactivation needs a two-pulse Inactivation run, but "
            f"run {run_id!r} is a {spec.protocol_type}.  Run run_voltage_clamp "
            "with protocol_preset 'Steady-State Inactivation'.",
            STEADY_STATE_INACTIVATION,
        )
    error = require_step_length(
        record, "Steady-state inactivation", STEADY_STATE_INACTIVATION
    )
    if error is not None:
        return error
    analysis = _iv(record)
    if isinstance(analysis, ToolError):
        return analysis
    result = guarded(lambda: compute_inactivation(analysis))
    if isinstance(result, ToolError):
        return result
    largest = min(p.peak_inward_current for p in result.points)
    if largest >= 0:
        return ToolError(
            "analysis_failed",
            f"The test pulse of run {run_id!r} drew no inward current after any "
            "prepulse.  Set test_pulse_voltage where the Na⁺ current activates, "
            "such as 0 mV.",
        )

    fit = result.boltzmann
    return InactivationResult(
        run_id=run_id,
        test_pulse_voltage_mv=float(spec.protocol_params["test_pulse_voltage"]),
        largest_peak_inward_current_ua_per_cm2=float(largest),
        fit_converged=fit.converged,
        v_half_mv=finite(fit.v_half) if fit.converged else None,
        slope_factor_mv=finite(fit.k) if fit.converged else None,
        per_sweep=tuple(
            InactivationPointResult(
                prepulse_voltage_mv=float(p.prepulse_voltage),
                peak_inward_current_ua_per_cm2=float(p.peak_inward_current),
                availability=float(p.h_normalized),
            )
            for p in result.points
        )
        if per_sweep
        else None,
        notes=(
            *record.summary.notes,
            *_total_current_note(
                record,
                "to remove them, run again with parameter_overrides that set "
                "their conductances to 0, such as {'{override}': 0}.",
            ),
        ),
    )
