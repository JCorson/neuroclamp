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
    ImpedanceProfile,
    PassiveProperties,
    SagPoint,
    analyze_aps,
    analyze_aps_from_result,
    analyze_fi,
    analyze_hyperpolarization,
    analyze_impedance,
    analyze_passive_properties,
    estimate_rheobase,
    impedance_unavailable_reason,
    run_membrane_test,
)
from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    SUBTHRESHOLD_RESPONSE,
)

from .._limits import MAX_LISTED_VALUES
from .._runs import (
    check_flag,
    check_sweep,
    even_indices,
    finite,
    guarded,
    incompatible,
    load_run,
    require_current_clamp,
    require_step_length,
    stimulus_window_ms,
)
from ..registry import RunRecord
from ..results import (
    FICurveResult,
    FIPointResult,
    HyperpolarizationResult,
    ImpedanceResult,
    ImpedanceSpectrum,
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


def _fires_before_stimulus(record: RunRecord, indices: list[int]) -> bool:
    """Tell whether any of some sweeps spikes before its stimulus starts.

    Such a cell fires without injected current, so spikes during or after the
    stimulus are not all evoked by it.

    Args:
        record: The run.
        indices: The sweeps to check.

    Returns:
        Whether a spike peaks before the stimulus in any of them.
    """
    start, _ = stimulus_window_ms(record)
    return any(
        spike.peak_time < start
        for i in indices
        for spike in analyze_aps_from_result(record.results[i]).spikes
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
    only as precise as the step size.  A cell that fires without injected
    current has no rheobase, and the result says so.  The F-I slope (gain) is
    not computed.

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
    if spec.protocol_type != "Step" or record.summary.sweep_count < 2:
        return incompatible(
            "An F-I curve needs a current-clamp Step family of at least two "
            f"sweeps, but {_describe(record)}.  Run run_current_clamp with "
            "protocol_preset 'F-I Curve', or a Step with min_stimulus below "
            "max_stimulus and a positive stimulus_step.",
            FI_CURVE,
        )
    error = require_step_length(record, "An F-I curve", FI_CURVE)
    if error is not None:
        return error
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
    # The library has no F-I slope (gain) yet: issue #491.
    rates = [p.mean_firing_rate for p in analysis.points if p.mean_firing_rate]
    start, end = stimulus_window_ms(record)
    indices = list(range(record.summary.sweep_count))
    if (rheobase is not None and rheobase <= 0) or _fires_before_stimulus(
        record, indices
    ):
        rheobase_note = (
            "The cell fires without injected current, so it has no rheobase and "
            "the spike counts include spontaneous firing during each step."
        )
    else:
        rheobase_note = _rheobase_note(levels, rheobase)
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
        notes=(*record.summary.notes, rheobase_note),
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
    if spec.protocol_type != "Step" or not indices:
        return incompatible(
            "Sag and rebound analysis needs a current-clamp Step run with at "
            f"least one negative step, but {_describe(record)} without one.  "
            "Run run_current_clamp with protocol_preset 'Hyperpolarization "
            "Steps'.",
            HYPERPOLARIZATION_STEPS,
        )
    error = require_step_length(
        record, "Sag and rebound analysis", HYPERPOLARIZATION_STEPS
    )
    if error is not None:
        return error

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
    if _fires_before_stimulus(record, indices):
        notes.append(
            "The cell fires before the step, so rebound spike counts include "
            "spontaneous spikes and do not by themselves show a rebound."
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


def _through_step(record: RunRecord, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the time and voltage of a sweep from its start to its step's end.

    Passive properties use only the baseline and the step, so spikes after the
    step, such as a rebound, do not disqualify the sweep.

    Args:
        record: The run.
        index: The sweep.

    Returns:
        Time in ms and voltage in mV, up to and including the step's end.
    """
    _, end = stimulus_window_ms(record)
    result = record.results[index]
    stop = int(np.searchsorted(result["time"], end, side="right"))
    return result["time"][:stop], result["voltage"][:stop]


def _silent_through_step(record: RunRecord, index: int) -> bool:
    """Tell whether a sweep has no spike before its step ends.

    Args:
        record: The run.
        index: The sweep.

    Returns:
        Whether the baseline and the step are free of spikes.
    """
    if not record.summary.sweeps[index].spike_count:
        return True
    return analyze_aps(*_through_step(record, index)).spike_count == 0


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
    time, voltage = _through_step(record, index)
    return guarded(
        lambda: analyze_passive_properties(
            time,
            voltage,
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

    The baseline and the step must be free of spikes; spikes after the step,
    such as a rebound, do not matter.  The response is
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
        if level != 0 and _silent_through_step(record, i)
    ]
    if sweep is None:
        if not eligible:
            return incompatible(
                f"Every step of run {run_id!r} either fires before it ends or "
                "injects no current.  Call membrane_test, which blocks the "
                "voltage-gated channels and so works for a cell that fires "
                "spontaneously, or run a smaller step, such as min_stimulus = "
                "max_stimulus = -1.",
                *presets,
            )
        index = min(eligible, key=lambda i: (abs(levels[i]), levels[i] > 0))
    else:
        checked = check_sweep(record, sweep)
        if isinstance(checked, ToolError):
            return checked
        if checked not in eligible:
            return incompatible(
                f"Sweep {checked} of run {run_id!r} fires before its step ends "
                "or injects no current, so it has no passive response.  Choose a "
                "subthreshold sweep or leave sweep out.",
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


def _spectrum(profile: ImpedanceProfile) -> ImpedanceSpectrum:
    """Thin an impedance profile's spectrum to at most 100 frequencies.

    Args:
        profile: The library's impedance profile.

    Returns:
        The thinned spectrum.
    """
    picked = even_indices(len(profile.frequencies), MAX_LISTED_VALUES)
    mohm = profile.magnitude_mohm
    return ImpedanceSpectrum(
        frequencies_hz=tuple(float(profile.frequencies[i]) for i in picked),
        magnitude_kohm_cm2=tuple(float(profile.magnitude[i]) for i in picked),
        magnitude_mohm=None if mohm is None else tuple(float(mohm[i]) for i in picked),
        phase_deg=tuple(float(profile.phase[i]) for i in picked),
    )


def _impedance_profile(record: RunRecord) -> ImpedanceProfile | None | ToolError:
    """Run the impedance analysis on a chirp run.

    Args:
        record: A Chirp run.

    Returns:
        The profile, ``None`` when the chirp cannot be analyzed, or the error
        the analysis raised.
    """
    start, end = stimulus_window_ms(record)
    params = record.summary.spec.protocol_params
    result = record.results[0]
    return guarded(
        lambda: analyze_impedance(
            result["time"],
            result["voltage"],
            record.stimulus[0],
            start,
            end,
            params["start_frequency"],
            params["end_frequency"],
            area_cm2=record.neuron.area_cm2,
        )
    )


def _impedance_failure(record: RunRecord) -> ToolError:
    """Explain why a chirp run has no impedance profile.

    Args:
        record: A Chirp run whose analysis returned nothing.

    Returns:
        The error.
    """
    start, end = stimulus_window_ms(record)
    params = record.summary.spec.protocol_params
    result = record.results[0]
    reason = impedance_unavailable_reason(
        result["time"],
        result["voltage"],
        record.stimulus[0],
        start,
        end,
        params["start_frequency"],
        params["end_frequency"],
    )
    return ToolError(
        "analysis_failed",
        f"No impedance profile for run {record.summary.run_id!r}: "
        f"{reason or 'the chirp produced too little usable signal in the band.'}",
    )


def impedance(
    run_id: str, include_spectrum: bool = False
) -> ImpedanceResult | ToolError:
    """Measure membrane impedance and subthreshold resonance from a chirp.

    Impedance is the ratio of the voltage and current spectra over the
    chirp's frequency band.  A resonance (an interior peak, typical of Ih or
    slow K⁺ currents) is reported with its frequency and quality factor;
    a passive membrane has none, and its largest impedance is near the input
    resistance.  The response must stay subthreshold; if the chirp evokes
    spikes, only the longest spike-free part is analyzed.

    Args:
        run_id: ID of a current-clamp Chirp run, such as a run of the
            'Frequency Response' protocol preset.
        include_spectrum: Also return the impedance at up to 100 frequencies.

    Returns:
        The resonance and largest impedance; or an error, such as
        ``incompatible_run`` naming the protocol to run.
    """
    record = load_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = require_current_clamp(
        record, "Impedance analysis", FREQUENCY_RESPONSE
    ) or check_flag("include_spectrum", include_spectrum)
    if error is not None:
        return error
    if record.summary.spec.protocol_type != CHIRP_PROTOCOL:
        return incompatible(
            f"Impedance analysis needs a Chirp, but {_describe(record)}.  Run "
            "run_current_clamp with protocol_preset 'Frequency Response'.",
            FREQUENCY_RESPONSE,
        )
    profile = _impedance_profile(record)
    if isinstance(profile, ToolError):
        return profile
    if profile is None:
        return _impedance_failure(record)

    notes = list(record.summary.notes)
    window = finite(profile.analyzed_window_ms)
    if window is not None:
        notes.append(
            f"The chirp evoked spikes, so only its longest spike-free {window:.0f} "
            "ms was analyzed, which covers part of the band; lower the amplitude "
            "or add a hyperpolarizing dc_offset to analyze all of it."
        )
    resonance = finite(profile.resonance_frequency)
    return ImpedanceResult(
        run_id=run_id,
        has_resonance=resonance is not None,
        resonance_frequency_hz=resonance,
        peak_impedance_kohm_cm2=finite(profile.peak_impedance),
        peak_impedance_mohm=finite(profile.peak_impedance_mohm),
        quality_factor=finite(profile.quality_factor),
        max_impedance_kohm_cm2=float(profile.max_impedance),
        max_impedance_mohm=finite(profile.max_impedance_mohm),
        band_start_hz=float(profile.frequencies[0]),
        band_end_hz=float(profile.frequencies[-1]),
        analyzed_window_ms=window,
        spectrum=_spectrum(profile) if include_spectrum else None,
        notes=tuple(notes),
    )
