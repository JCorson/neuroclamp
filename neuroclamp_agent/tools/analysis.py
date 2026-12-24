"""Tools that analyze a stored step or voltage-clamp run.

Each tool takes the ID of a run from ``run_current_clamp`` or
``run_voltage_clamp``, makes one library analysis of it and returns the
library's result with the run's notes.  A run the analysis cannot use gives an
``incompatible_run`` error that names protocol presets that suit it.
"""

from neuroclamp.analysis import (
    GVAnalysisResult,
    HyperpolarizationAnalysisResult,
    InactivationAnalysisResult,
    IVAnalysisResult,
    TauVAnalysisResult,
    analyze_fi,
    analyze_gv,
    analyze_hyperpolarization,
    analyze_inactivation,
    analyze_iv,
    analyze_tau_v,
    estimate_fi_slope,
    estimate_rheobase,
)
from neuroclamp.constants import (
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    STEADY_STATE_INACTIVATION,
)

from ..results import AnalysisReport, FICurveReport, ToolError
from ._analysis import analyze, check_flag, check_number, find_run

_IV_PRESETS = (IV_CURVE, NA_CHANNEL_ACTIVATION)


def fi_curve(run_id: str) -> FICurveReport | ToolError:
    """Measure the firing-rate versus current (F-I) curve, rheobase and slope.

    Use it on a current-clamp step family such as the ``F-I Curve`` protocol
    preset.  The report has one point per sweep and the rheobase with the steps
    that bracket it.

    A point's rates come from the intervals between spikes.  When its
    ``fires_throughout`` is false, firing stopped before the step ended, so they
    describe only the first part of the step and can be misleadingly high.

    ``slope`` is the gain: a line fitted to the mean firing rate from
    ``lowest_step`` to ``highest_step``, over the steps that fire throughout, up
    to the highest rate.  It is null when fewer than two different currents are
    left: use stronger steps if few steps fire, or weaker or finer ones if firing
    stops early.  It depends on the range and duration of the steps, so compare
    slopes only between runs with similar steps, and give the fitted range with
    the value.  ``slope_hz_per_na`` uses the preset's membrane area.  Most
    presets' areas are close to that of the soma alone, so it can be larger than
    in a recording from a whole cell with dendrites.  It is null for a preset
    with no area.

    Args:
        run_id: ID of a current-clamp Step run of at least two sweeps.

    Returns:
        The F-I curve, rheobase and slope, or why they could not be computed.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    fi = analyze(lambda: analyze_fi(record.run), (FI_CURVE,))
    if isinstance(fi, ToolError):
        return fi
    return FICurveReport(
        run_id=record.summary.run_id,
        fi=fi,
        rheobase=estimate_rheobase(fi),
        slope=estimate_fi_slope(fi, area_cm2=record.run.neuron.area_cm2),
        notes=record.summary.notes,
    )


def hyperpolarization(
    run_id: str,
) -> AnalysisReport[HyperpolarizationAnalysisResult] | ToolError:
    """Measure the sag and rebound responses to hyperpolarizing steps.

    Use it on a current-clamp step family with negative steps, such as the
    ``Hyperpolarization Steps`` protocol preset.  Sweeps with a zero or
    positive step are left out.

    ``sag_ratio`` is the fraction of the peak deflection that relaxes back by
    the end of the step: ``(steady_state_voltage - peak_voltage) /
    (baseline_voltage - peak_voltage)``.  0 means no sag, and a larger ratio
    means more.  Some papers call the steady-state over peak deflection the sag
    ratio; that is ``1 - sag_ratio``.  The baseline is the mean voltage
    over the last 10 ms before the step.  The ratio is null when the neuron
    spikes in the 50 ms before the step or during it, when there is no voltage
    before the step, or when the step does not hyperpolarize the neuron.  It varies
    with the step's size and duration, so compare matched steps and do not
    average it across steps.

    Args:
        run_id: ID of a current-clamp Step run with negative steps.

    Returns:
        One sag and rebound measurement per hyperpolarizing sweep, or why they
        could not be measured.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    result = analyze(
        lambda: analyze_hyperpolarization(record.run), (HYPERPOLARIZATION_STEPS,)
    )
    if isinstance(result, ToolError):
        return result
    return AnalysisReport(record.summary.run_id, result, record.summary.notes)


def iv_curve(run_id: str) -> AnalysisReport[IVAnalysisResult] | ToolError:
    """Measure the current-voltage (I-V) curve of a voltage-clamp step family.

    Use it on a voltage-clamp Step run such as the ``I-V Curve`` or
    ``Na+ Channel Activation`` protocol presets.  The curve is of the total
    ionic current.

    Args:
        run_id: ID of a voltage-clamp Step run of at least two sweeps.

    Returns:
        The I-V points sorted by voltage, or why they could not be measured.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    result = analyze(lambda: analyze_iv(record.run), _IV_PRESETS)
    if isinstance(result, ToolError):
        return result
    return AnalysisReport(record.summary.run_id, result, record.summary.notes)


def gv_curve(
    run_id: str, reversal_potential: float | None = None
) -> AnalysisReport[GVAnalysisResult] | ToolError:
    """Measure the activation conductance-voltage (G-V) curve.

    Use it on a voltage-clamp Step run in which Na⁺ dominates the peak inward
    current, such as the ``Na+ Channel Activation`` protocol preset, which
    blocks the other channels.  It converts each step's peak inward current to
    a conductance and fits a Boltzmann sigmoid.

    Args:
        run_id: ID of a voltage-clamp Step run of at least two sweeps.
        reversal_potential: Reversal potential in mV for the driving force, or
            ``None`` to use that of the neuron's Na⁺ channel.

    Returns:
        The conductance points and the Boltzmann fit, or why they could not be
        computed.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = check_number(reversal_potential, "reversal_potential")
    if error is not None:
        return error
    result = analyze(lambda: analyze_gv(record.run, reversal_potential), _IV_PRESETS)
    if isinstance(result, ToolError):
        return result
    return AnalysisReport(record.summary.run_id, result, record.summary.notes)


def inactivation(
    run_id: str,
) -> AnalysisReport[InactivationAnalysisResult] | ToolError:
    """Measure the steady-state inactivation curve.

    Use it on a voltage-clamp Inactivation run such as the
    ``Steady-State Inactivation`` protocol preset.  It normalizes the peak
    inward current of each sweep's test pulse against the conditioning
    voltage and fits a Boltzmann sigmoid.

    Args:
        run_id: ID of a voltage-clamp Inactivation run of at least two sweeps.

    Returns:
        The normalized availability points and the Boltzmann fit, or why they
        could not be computed.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    result = analyze(
        lambda: analyze_inactivation(record.run), (STEADY_STATE_INACTIVATION,)
    )
    if isinstance(result, ToolError):
        return result
    return AnalysisReport(record.summary.run_id, result, record.summary.notes)


def tau_v(
    run_id: str, fit_inactivation: bool = True
) -> AnalysisReport[TauVAnalysisResult] | ToolError:
    """Measure the activation and inactivation time constants against voltage.

    Use it on a voltage-clamp Step run such as the ``I-V Curve`` or
    ``Na+ Channel Activation`` protocol presets.  The time constants come from
    the total current, so at strong depolarizations the large K⁺ current masks
    Na⁺ inactivation; use the ``Na+ Channel Activation`` preset, which blocks
    the other channels, for the Na⁺ kinetics.

    Args:
        run_id: ID of a voltage-clamp Step run of at least two sweeps.
        fit_inactivation: Whether to fit the inactivation time constants; use
            ``False`` to skip them.

    Returns:
        The time constants of each step sorted by voltage, or why they could
        not be measured.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = check_flag(fit_inactivation, "fit_inactivation")
    if error is not None:
        return error
    result = analyze(
        lambda: analyze_tau_v(record.run, fit_inactivation=fit_inactivation),
        _IV_PRESETS,
    )
    if isinstance(result, ToolError):
        return result
    return AnalysisReport(record.summary.run_id, result, record.summary.notes)
