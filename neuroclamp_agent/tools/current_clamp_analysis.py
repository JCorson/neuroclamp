"""Tools that measure the response of a stored current-clamp run to its steps.

Each tool analyzes one run from the registry by its ID, checks that the run is
the protocol the analysis needs, and returns compact measurements with units in
the field names.
"""

import numpy as np

from neuroclamp import (
    MEMBRANE_TEST_CURRENT,
    FIAnalysisResult,
    HyperpolarizationAnalysisResult,
    PassiveProperties,
    SagPoint,
    analyze_fi,
    analyze_hyperpolarization,
    analyze_passive_properties,
    estimate_rheobase,
    run_membrane_test,
)
from neuroclamp.constants import (
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
    SUBTHRESHOLD_RESPONSE,
)

from .._runs import (
    check_flag,
    check_sweep,
    finite,
    guarded,
    incompatible,
    load_run,
    require_current_clamp,
    stimulus_window_ms,
)
from ..registry import RunRecord
from ..results import (
    FICurveResult,
    FIPointResult,
    HyperpolarizationResult,
    PassivePropertiesResult,
    SagPointResult,
    ToolError,
)

#: Time after a hyperpolarizing step in ms in which rebound spikes are counted.
_REBOUND_WINDOW_MS: float = 50.0

#: Shortest step in ms from which passive properties can be measured.
_MIN_PASSIVE_STEP_MS: float = 2.0


def _describe(record: RunRecord) -> str:
    """Describe a run's protocol for an error message.

    Args:
        record: The run.

    Returns:
        For example ``"run 'ab12cd34' is a Ramp of 1 sweep"``.
    """
    summary = record.summary
    plural = "" if summary.sweep_count == 1 else "s"
    return (
        f"run {summary.run_id!r} is a {summary.spec.protocol_type} of "
        f"{summary.sweep_count} sweep{plural}"
    )


def _levels(record: RunRecord) -> list[float]:
    """Return the step current of each sweep of a Step run.

    Args:
        record: A Step run.

    Returns:
        One current per sweep in µA/cm².
    """
    return [float(sweep.stimulus or 0.0) for sweep in record.summary.sweeps]


def _voltages(record: RunRecord, indices: list[int]) -> list[np.ndarray]:
    """Return the voltage traces of some sweeps.

    Args:
        record: The run.
        indices: The sweeps.

    Returns:
        One voltage array per sweep in mV.
    """
    return [record.results[i]["voltage"] for i in indices]


def _fi(record: RunRecord) -> FIAnalysisResult | ToolError:
    """Run the F-I analysis on every sweep of a Step run.

    Args:
        record: The run.

    Returns:
        The analysis, or the error it raised.
    """
    start, end = stimulus_window_ms(record)
    indices = list(range(record.summary.sweep_count))
    return guarded(
        lambda: analyze_fi(
            record.results[0]["time"],
            _voltages(record, indices),
            _levels(record),
            start,
            end,
        )
    )


def _rheobase_note(levels: list[float], rheobase: float | None) -> str:
    """Say how precisely the steps locate the rheobase.

    Args:
        levels: Step currents of the run in µA/cm², ascending.
        rheobase: Smallest step current that fired, or ``None``.

    Returns:
        The note.
    """
    if rheobase is None:
        return "No step evoked a spike during the stimulus; raise max_stimulus."
    below = [level for level in levels if level < rheobase]
    if not below:
        return (
            f"The lowest step, {rheobase:g} µA/cm², already fires, so the rheobase "
            "is at or below it; lower min_stimulus to bracket it."
        )
    return (
        f"The rheobase lies between {max(below):g} and {rheobase:g} µA/cm²; a "
        "smaller stimulus_step locates it more precisely."
    )


def fi_curve(run_id: str) -> FICurveResult | ToolError:
    """Measure the frequency-current (F-I) curve and rheobase of a step family.

    Only spikes whose threshold falls during the step are counted, so a cell
    that fires spontaneously before or after the step does not inflate the
    curve.  The rheobase is the smallest step that evoked a spike, so it is
    only as precise as the step size.  The F-I slope (gain) is not computed.

    Args:
        run_id: ID of a current-clamp Step family with at least two sweeps,
            such as a run of the 'F-I Curve' protocol preset.

    Returns:
        The rheobase, the highest mean firing rate and one point per step; or
        an ``incompatible_run`` error naming the protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = require_current_clamp(record, "An F-I curve", FI_CURVE)
    if error is not None:
        return error
    spec = record.summary.spec
    if (
        spec.protocol_type != "Step"
        or record.summary.sweep_count < 2
        or spec.protocol_params["stimulus_duration"] <= 0
    ):
        return incompatible(
            "An F-I curve needs a current-clamp Step family of at least two "
            f"sweeps, but {_describe(record)}.  Run run_current_clamp with "
            "protocol_preset 'F-I Curve', or a Step with min_stimulus below "
            "max_stimulus and a positive stimulus_step.",
            FI_CURVE,
        )
    levels = sorted(_levels(record))
    if levels[-1] <= 0:
        return incompatible(
            f"Every step of run {run_id!r} is hyperpolarizing, so it cannot "
            "evoke firing.  Use the hyperpolarization tool for this run, or run "
            "the 'F-I Curve' protocol preset.",
            FI_CURVE,
        )

    analysis = _fi(record)
    if isinstance(analysis, ToolError):
        return analysis
    rheobase = estimate_rheobase(analysis)
    rates = [p.mean_firing_rate for p in analysis.points if p.mean_firing_rate]
    start, end = stimulus_window_ms(record)
    return FICurveResult(
        run_id=run_id,
        stimulus_start_ms=start,
        stimulus_end_ms=end,
        rheobase_ua_per_cm2=finite(rheobase),
        max_mean_firing_rate_hz=finite(max(rates)) if rates else None,
        points=tuple(
            FIPointResult(
                current_ua_per_cm2=float(p.current_step),
                spike_count=p.spike_count,
                mean_firing_rate_hz=finite(p.mean_firing_rate),
                initial_firing_rate_hz=finite(p.initial_firing_rate),
                steady_state_firing_rate_hz=finite(p.steady_state_firing_rate),
            )
            for p in analysis.points
        ),
        notes=(*record.summary.notes, _rheobase_note(levels, rheobase)),
    )


def _sag_point(point: SagPoint) -> SagPointResult:
    """Convert the sag measurement of one step to its record.

    Args:
        point: The library's measurement.

    Returns:
        The record.
    """
    return SagPointResult(
        current_ua_per_cm2=float(point.current_step),
        peak_voltage_mv=float(point.peak_voltage),
        steady_state_voltage_mv=float(point.steady_state_voltage),
        sag_amplitude_mv=float(point.sag_amplitude),
        rebound_spike_count=point.rebound_spike_count,
    )


def _hyperpolarization(
    record: RunRecord, indices: list[int]
) -> HyperpolarizationAnalysisResult | ToolError:
    """Run the sag and rebound analysis on some sweeps of a Step run.

    Args:
        record: The run.
        indices: The hyperpolarizing sweeps.

    Returns:
        The analysis, or the error it raised.
    """
    start, end = stimulus_window_ms(record)
    levels = _levels(record)
    return guarded(
        lambda: analyze_hyperpolarization(
            record.results[0]["time"],
            _voltages(record, indices),
            [levels[i] for i in indices],
            start,
            end,
            rebound_window_ms=_REBOUND_WINDOW_MS,
        )
    )


def hyperpolarization(
    run_id: str, per_sweep: bool = False
) -> HyperpolarizationResult | ToolError:
    """Measure sag during and rebound spikes after hyperpolarizing steps.

    Sag is the depolarizing drift during a hyperpolarizing step, typical of
    Ih.  Rebound spikes are counted in the 50 ms after the step ends, whatever
    their mechanism (T-type Ca²⁺, Ih or anode-break excitation); use
    ``burst_metrics`` to tell whether they form a burst.  Only the sweeps with
    negative current are analyzed.

    Args:
        run_id: ID of a current-clamp Step run with at least one negative
            step, such as a run of the 'Hyperpolarization Steps' preset.
        per_sweep: Also return the sag and rebound of every step.

    Returns:
        The step with the largest sag and the most rebound spikes; or an
        ``incompatible_run`` error naming the protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = require_current_clamp(
        record, "Sag and rebound analysis", HYPERPOLARIZATION_STEPS
    ) or check_flag("per_sweep", per_sweep)
    if error is not None:
        return error
    spec = record.summary.spec
    levels = _levels(record)
    indices = [i for i, level in enumerate(levels) if level < 0]
    if (
        spec.protocol_type != "Step"
        or spec.protocol_params["stimulus_duration"] <= 0
        or not indices
    ):
        return incompatible(
            "Sag and rebound analysis needs a current-clamp Step run with at "
            f"least one negative step, but {_describe(record)} without one.  "
            "Run run_current_clamp with protocol_preset 'Hyperpolarization "
            "Steps'.",
            HYPERPOLARIZATION_STEPS,
        )

    analysis = _hyperpolarization(record, indices)
    if isinstance(analysis, ToolError):
        return analysis
    points = [_sag_point(point) for point in analysis.points]
    largest = max(points, key=lambda p: p.sag_amplitude_mv)
    most = max(points, key=lambda p: p.rebound_spike_count)
    notes = list(record.summary.notes)
    if len(indices) < len(levels):
        notes.append(
            f"Only the {len(indices)} sweeps with negative current were analyzed."
        )
    if spec.protocol_params["post_stimulus_duration"] < _REBOUND_WINDOW_MS:
        notes.append(
            "The sweep ends less than 50 ms after the step, so rebound spikes "
            "after its end are not counted; raise post_stimulus_duration."
        )
    return HyperpolarizationResult(
        run_id=run_id,
        sweep_count=len(points),
        largest_sag=largest,
        max_rebound_spike_count=most.rebound_spike_count,
        current_at_max_rebound_ua_per_cm2=most.current_ua_per_cm2
        if most.rebound_spike_count
        else None,
        rebound_window_ms=_REBOUND_WINDOW_MS,
        per_sweep=tuple(points) if per_sweep else None,
        notes=tuple(notes),
    )


def _passive_record(
    run_id: str,
    method: str,
    sweep_index: int | None,
    current: float,
    properties: PassiveProperties,
    notes: list[str],
) -> PassivePropertiesResult:
    """Convert passive properties to their record.

    Args:
        run_id: The run analyzed.
        method: ``"sweep"`` or ``"membrane_test"``.
        sweep_index: The step analyzed, or ``None``.
        current: Step current in µA/cm².
        properties: The library's measurement.
        notes: Caveats so far.

    Returns:
        The record.
    """
    if not properties.fit_converged:
        notes.append(
            "The exponential fit did not converge, so the time constant is the "
            "time to 63 % of the deflection."
        )
    return PassivePropertiesResult(
        run_id=run_id,
        method=method,
        sweep_index=sweep_index,
        current_ua_per_cm2=float(current),
        input_resistance_kohm_cm2=float(properties.input_resistance),
        time_constant_ms=float(properties.time_constant),
        capacitance_uf_per_cm2=finite(properties.membrane_capacitance),
        input_resistance_mohm=finite(properties.input_resistance_mohm),
        capacitance_pf=finite(properties.membrane_capacitance_pf),
        area_cm2=finite(properties.area_cm2),
        fit_converged=properties.fit_converged,
        notes=tuple(notes),
    )


def _measure_step(
    record: RunRecord, index: int
) -> PassiveProperties | None | ToolError:
    """Measure the passive properties of one step of a run.

    Args:
        record: The run.
        index: The step.

    Returns:
        The properties, ``None`` when the step is not measurable, or the error
        the analysis raised.
    """
    start, end = stimulus_window_ms(record)
    result = record.results[index]
    return guarded(
        lambda: analyze_passive_properties(
            result["time"],
            result["voltage"],
            _levels(record)[index],
            start,
            end,
            area_cm2=record.neuron.area_cm2,
        )
    )


def passive_properties(
    run_id: str, sweep: int | None = None
) -> PassivePropertiesResult | ToolError:
    """Measure input resistance, time constant and capacitance from a step.

    The step must be subthreshold, with a baseline before it.  The response is
    that of the whole model, so currents active near rest, such as Ih, shape
    it as they would in a recording; ``membrane_test`` measures the passive
    membrane alone.  Absolute values in MΩ and pF are given for neurons with a
    declared membrane area.

    Args:
        run_id: ID of a current-clamp Step run with a subthreshold step, such
            as the 'Subthreshold Response' or 'Hyperpolarization Steps'
            preset.
        sweep: Step to analyze, from 0; when left out, the smallest nonzero
            step without spikes, which gives the most linear response.

    Returns:
        The passive properties; or an ``incompatible_run`` error naming the
        protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    presets = (SUBTHRESHOLD_RESPONSE, HYPERPOLARIZATION_STEPS)
    error = require_current_clamp(record, "Passive-property analysis", *presets)
    if error is not None:
        return error
    spec = record.summary.spec
    if (
        spec.protocol_type != "Step"
        or spec.protocol_params["pre_stimulus_duration"] <= 0
        or spec.protocol_params["stimulus_duration"] < _MIN_PASSIVE_STEP_MS
    ):
        return incompatible(
            "Passive-property analysis needs a current-clamp Step with a "
            "baseline before it and at least 2 ms of step, but "
            f"{_describe(record)}.  Run a small subthreshold step, such as the "
            "'Subthreshold Response' preset, or call membrane_test.",
            *presets,
        )

    levels = _levels(record)
    eligible = [
        i
        for i, level in enumerate(levels)
        if level != 0 and not record.summary.sweeps[i].spike_count
    ]
    if sweep is None:
        if not eligible:
            return incompatible(
                f"Every step of run {run_id!r} either fires or injects no "
                "current.  Run a smaller step, such as min_stimulus = "
                "max_stimulus = -1, or call membrane_test.",
                *presets,
            )
        index = min(eligible, key=lambda i: (abs(levels[i]), levels[i] > 0))
    else:
        checked = check_sweep(record, sweep)
        if isinstance(checked, ToolError):
            return checked
        if checked not in eligible:
            return incompatible(
                f"Sweep {checked} of run {run_id!r} fires or injects no current, "
                "so it has no passive response.  Choose a subthreshold sweep or "
                "leave sweep out.",
                *presets,
            )
        index = checked

    properties = _measure_step(record, index)
    if isinstance(properties, ToolError):
        return properties
    if properties is None:
        return ToolError(
            "analysis_failed",
            f"Sweep {index} of run {run_id!r} has no measurable baseline or "
            "steady state.  Lengthen pre_stimulus_duration and "
            "stimulus_duration, or call membrane_test.",
        )
    notes = [
        *record.summary.notes,
        "Measured on the full model, so voltage-gated currents active near "
        "rest are included; membrane_test measures the passive membrane alone.",
    ]
    return _passive_record(run_id, "sweep", index, levels[index], properties, notes)


def membrane_test(run_id: str) -> PassivePropertiesResult | ToolError:
    """Measure the passive membrane of a run's neuron, as with channel blockers.

    Every voltage-gated channel is removed, as TTX and TEA would block them,
    and a -0.5 µA/cm² step is applied from the leak reversal potential.  The
    result is the input resistance, time constant and capacitance of the
    passive membrane of the neuron as it was run, including any parameter
    overrides.  Any run of the neuron will do; ``passive_properties`` instead
    measures the full model's response to one of the run's own steps.

    Args:
        run_id: ID of any run of the neuron, in either clamp mode.

    Returns:
        The passive properties; or an error when the neuron has no leak
        conductance left to measure.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    neuron = record.neuron
    if not any(ch.g_max > 0 for ch in neuron.channels if not ch.gating_variables):
        return ToolError(
            "analysis_failed",
            f"The neuron of run {run_id!r} has no passive conductance, so its "
            "input resistance is unbounded.  The protocol may have blocked the "
            "leak; run membrane_test on a run without channel blocks.",
        )
    properties = guarded(lambda: run_membrane_test(neuron))
    if isinstance(properties, ToolError):
        return properties
    if properties is None:
        return ToolError(
            "analysis_failed",
            f"The membrane test of run {run_id!r} produced no measurable step.",
        )
    notes = []
    blocked = record.summary.spec.blocked_channels
    if blocked:
        notes.append(
            f"The run's protocol blocked {', '.join(blocked)}, and the test "
            "keeps those blocks."
        )
    return _passive_record(
        run_id, "membrane_test", None, MEMBRANE_TEST_CURRENT, properties, notes
    )
