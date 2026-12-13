"""Pure analysis-formatting helpers for SimulationState.

Each helper takes ``neuroclamp`` analysis dataclasses or :class:`Sweep` lists
and returns display dicts: JSON-serializable ones ready for AnalysisState,
and, from :func:`_build_phase_plane_data`, the traces the phase-plane figure
is built from.  None of these functions touches Reflex state; they are
extracted here so the sweep executor and ``SimulationState`` itself can
remain focused on flow control rather than display formatting.
"""

import logging
from typing import Any

import numpy as np

import neuroclamp
from neuroclamp.analysis.fi_curve import _fi_point_from_ap_result
from neuroclamp.analysis.hyperpolarization import _sag_point_from_ap_result
from neuroclamp.constants import CURRENT_CLAMP
from neuroclamp_ui.sweep import Sweep

logger = logging.getLogger(__name__)

#: Number of voltage points used for a pre-computed Boltzmann fit curve
#: (shared by the g-V activation curve and the h∞ inactivation curve).
_BOLTZMANN_FIT_POINTS = 200


def _fmt_optional(value: "float | None", fmt: str) -> str:
    """Format a float value, or return an em-dash when the value is None.

    Args:
        value: The float to format, or None.
        fmt: Python format spec string (e.g. ``".1f"``).

    Returns:
        A formatted string or ``"—"`` when value is None.
    """
    return f"{value:{fmt}}" if value is not None else "—"


def _format_spike_dict(index: int, spike: "neuroclamp.SpikeMetrics") -> dict[str, Any]:
    """Serialize a single :class:`~neuroclamp.SpikeMetrics` to a display dict.

    Args:
        index: Display index to assign (may differ from spike.index in
            multi-sweep mode where spikes are renumbered globally).
        spike: The spike to serialize.

    Returns:
        A dict with pre-formatted string values for each metric column
        (``index``, ``threshold_voltage``, ``peak_voltage``, ``rise_time``,
        ``half_width``, ``ahp_depth``).
    """
    return {
        "index": index,
        "threshold_voltage": f"{spike.threshold_voltage:.1f}",
        "peak_voltage": f"{spike.peak_voltage:.1f}",
        "rise_time": f"{spike.rise_time:.2f}",
        "half_width": f"{spike.half_width:.2f}",
        "ahp_depth": _fmt_optional(spike.ahp_depth, ".1f"),
    }


def _format_ca_transient_dict(
    index: int, transient: "neuroclamp.CalciumTransient"
) -> dict[str, Any]:
    """Serialize a single :class:`~neuroclamp.CalciumTransient` to a display dict.

    The ``decay_tau`` column carries a trailing ``*`` when the τ value came
    from the 1/e fallback rather than a converged ``curve_fit``, so the user
    can tell when the decay-fit convergence failed.

    Args:
        index: Display index to assign.
        transient: The transient to serialize.

    Returns:
        A dict with pre-formatted string values for each metric column
        (``index``, ``sweep_index``, ``peak_time``, ``peak_concentration``,
        ``time_to_peak``, ``decay_tau``, ``amplitude``).  All concentrations
        are in µM and all times in ms.  ``sweep_index`` is 0 for
        single-sweep results; multi-sweep callers overwrite it with a
        1-based sweep number.
    """
    if transient.decay_tau is None:
        decay_str = "—"
    elif transient.decay_fit_converged:
        decay_str = f"{transient.decay_tau:.1f}"
    else:
        decay_str = f"{transient.decay_tau:.1f}*"

    return {
        "index": index,
        "sweep_index": 0,
        "peak_time": f"{transient.peak_time:.1f}",
        "peak_concentration": f"{transient.peak_concentration:.3f}",
        "time_to_peak": f"{transient.time_to_peak:.2f}",
        "decay_tau": decay_str,
        "amplitude": f"{transient.amplitude:.3f}",
    }


def _serialize_ca_transient_summary(
    result: "neuroclamp.CalciumTransientAnalysisResult",
) -> dict[str, Any]:
    """Serialize the aggregate part of a calcium-transient analysis.

    Args:
        result: The analysis result to summarize.

    Returns:
        A dict with pre-formatted string values for the metrics-panel
        aggregate row.  All concentrations are in µM and all times in ms.
    """
    return {
        "transient_count": str(result.transient_count),
        "baseline_concentration": _fmt_optional(result.baseline_concentration, ".3f"),
        "mean_peak_concentration": _fmt_optional(result.mean_peak_concentration, ".3f"),
        "mean_time_to_peak": _fmt_optional(result.mean_time_to_peak, ".2f"),
        "mean_decay_tau": _fmt_optional(result.mean_decay_tau, ".1f"),
        "mean_amplitude": _fmt_optional(result.mean_amplitude, ".3f"),
    }


def _compute_ca_transient_data(
    result: "neuroclamp.SimulationResult",
) -> "tuple[list[dict[str, Any]], dict[str, Any]]":
    """Compute serialized calcium-transient analysis from a single-sweep result.

    Returns empty ``([], {})`` when the simulation result has no ``ca_i``
    field (i.e. calcium dynamics were not active) or when no transients
    were detected.

    Args:
        result: A single-sweep :class:`~neuroclamp.SimulationResult`.

    Returns:
        A 2-tuple ``(metrics, summary)`` where ``metrics`` is a list of
        per-transient display dicts and ``summary`` is the aggregate summary
        dict.  Both are empty when no transients were detected.
    """
    analysis = neuroclamp.analyze_calcium_transients_from_result(result)
    if analysis is None or analysis.transient_count == 0:
        return [], {}

    metrics = [
        _format_ca_transient_dict(i, t) for i, t in enumerate(analysis.transients)
    ]
    summary = _serialize_ca_transient_summary(analysis)
    return metrics, summary


def _compute_multi_sweep_ca_transient_data(
    sweeps: "list[Sweep]",
) -> "tuple[list[dict[str, Any]], dict[str, Any]]":
    """Pool calcium-transient analysis across a multi-sweep simulation result.

    Used for both multi-sweep current clamp and multi-sweep voltage clamp:
    each sweep that exposes a ``ca_i`` trace is analyzed in isolation, and
    each per-transient display dict carries its 1-based ``sweep_index`` (in
    protocol order) so the UI can identify which sweep produced which
    transient.  Aggregate summary statistics are pooled across all sweeps.

    Args:
        sweeps: Ordered list of :class:`Sweep` objects.

    Returns:
        A 2-tuple ``(metrics, summary)`` of pre-formatted display dicts.  Both
        are empty when no sweep has a ``ca_i`` field or when no transients
        were detected across the pool.
    """
    pooled: list[tuple[int, neuroclamp.CalciumTransient]] = []
    baselines: list[float] = []
    for sweep_idx, sweep in enumerate(sweeps):
        ca_trace = sweep.channel_gating.get("ca_i")
        if ca_trace is None or ca_trace.size == 0:
            continue
        time_arr = sweep.time
        ca_arr = ca_trace
        analysis = neuroclamp.analyze_calcium_transients(time_arr, ca_arr)
        if analysis.baseline_concentration is not None:
            baselines.append(analysis.baseline_concentration)
        pooled.extend((sweep_idx, t) for t in analysis.transients)

    if not pooled:
        return [], {}

    metrics: list[dict[str, Any]] = []
    for i, (sweep_idx, transient) in enumerate(pooled):
        entry = _format_ca_transient_dict(i, transient)
        # 1-based sweep number for direct display in the UI table.
        entry["sweep_index"] = sweep_idx + 1
        metrics.append(entry)

    peak_vals = [t.peak_concentration for _, t in pooled]
    ttp_vals = [t.time_to_peak for _, t in pooled]
    amp_vals = [t.amplitude for _, t in pooled]
    tau_vals = [t.decay_tau for _, t in pooled if t.decay_tau is not None]

    summary: dict[str, Any] = {
        "transient_count": str(len(pooled)),
        "baseline_concentration": _fmt_optional(
            float(np.mean(baselines)) if baselines else None, ".3f"
        ),
        "mean_peak_concentration": f"{float(np.mean(peak_vals)):.3f}",
        "mean_time_to_peak": f"{float(np.mean(ttp_vals)):.2f}",
        "mean_decay_tau": _fmt_optional(
            float(np.mean(tau_vals)) if tau_vals else None, ".1f"
        ),
        "mean_amplitude": f"{float(np.mean(amp_vals)):.3f}",
    }
    return metrics, summary


def _format_burst_dict(index: int, burst: "neuroclamp.BurstMetrics") -> dict[str, Any]:
    """Serialize a single :class:`~neuroclamp.BurstMetrics` to a display dict.

    Args:
        index: Display index to assign.  May differ from ``burst.index`` when
            multi-sweep results are pooled.
        burst: The burst to serialize.

    Returns:
        A dict with pre-formatted string values for each metric column
        (``index``, ``sweep_index``, ``start_time``, ``end_time``,
        ``duration``, ``spike_count``, ``intra_burst_frequency``,
        ``mean_intra_burst_isi``).  ``sweep_index`` is 0 for single-sweep
        results; multi-sweep callers overwrite it with a 1-based sweep
        number.
    """
    return {
        "index": index,
        "sweep_index": 0,
        "start_time": f"{burst.start_time:.1f}",
        "end_time": f"{burst.end_time:.1f}",
        "duration": f"{burst.duration:.1f}",
        "spike_count": str(burst.spike_count),
        "intra_burst_frequency": _fmt_optional(burst.intra_burst_frequency, ".1f"),
        "mean_intra_burst_isi": _fmt_optional(burst.mean_intra_burst_isi, ".2f"),
    }


def _serialize_burst_summary(
    result: "neuroclamp.BurstAnalysisResult",
) -> dict[str, Any]:
    """Serialize the aggregate part of a burst-analysis result.

    Args:
        result: The analysis result to summarize.

    Returns:
        A dict with pre-formatted string values for the metrics-panel
        aggregate row.  Frequencies are in Hz, durations and intervals in ms,
        and ``duty_cycle`` is reported as a fraction with 3 decimals.
    """
    return {
        "burst_count": str(result.burst_count),
        "unburst_spike_count": str(result.unburst_spike_count),
        "mean_spikes_per_burst": _fmt_optional(result.mean_spikes_per_burst, ".2f"),
        "mean_intra_burst_frequency": _fmt_optional(
            result.mean_intra_burst_frequency, ".1f"
        ),
        "mean_inter_burst_interval": _fmt_optional(
            result.mean_inter_burst_interval, ".1f"
        ),
        "duty_cycle": _fmt_optional(result.duty_cycle, ".3f"),
        "isi_threshold_ms": f"{result.isi_threshold_ms:.1f}",
        "threshold_method": result.threshold_method,
    }


def _compute_burst_data(
    ap_result: "neuroclamp.APAnalysisResult",
    time_arr: np.ndarray,
) -> "tuple[list[dict[str, Any]], dict[str, Any]]":
    """Compute serialized burst-analysis from a single-sweep AP result.

    Returns ``([], {})`` when the spike train is too short to support any
    burst analysis (fewer than 2 spikes); otherwise always emits the
    summary so the UI can surface the threshold and method even when zero
    bursts were detected.

    Args:
        ap_result: AP analysis from :func:`neuroclamp.analyze_aps_from_result`.
        time_arr: The recording's time array (ms); used to compute the
            window length for the duty cycle.

    Returns:
        A 2-tuple ``(metrics, summary)`` where ``metrics`` is a list of
        per-burst display dicts (empty when no bursts were detected) and
        ``summary`` is the aggregate summary dict.
    """
    if ap_result.spike_count < 2:
        return [], {}

    total_duration_ms = float(time_arr[-1] - time_arr[0]) if len(time_arr) > 1 else 0.0
    analysis = neuroclamp.analyze_bursts(
        ap_result,
        total_duration_ms=total_duration_ms,
        _trace_end_time_ms=float(time_arr[-1]),
    )
    metrics = [_format_burst_dict(i, b) for i, b in enumerate(analysis.bursts)]
    summary = _serialize_burst_summary(analysis)
    return metrics, summary


def _compute_multi_sweep_burst_data(
    sweeps: "list[Sweep]",
) -> "tuple[list[dict[str, Any]], dict[str, Any]]":
    """Pool burst analysis across the current-clamp sweeps of a multi-sweep run.

    Each current-clamp sweep is analyzed in isolation; the resulting bursts
    are pooled with a 1-based ``sweep_index`` so the UI table can identify
    the source sweep.  Aggregate metrics are computed by pooling across all
    bursts (intra-burst frequency, spikes/burst) or all per-sweep IBIs
    (inter-burst interval), so each metric is a true mean over its
    underlying observations rather than a mean of per-sweep means.
    ``duty_cycle`` is total burst time divided by total CC-sweep duration.

    The ``isi_threshold_ms`` shown in the summary is the median across
    analyzed sweeps; the ``threshold_method`` is a single label when every
    sweep agreed (``"auto-histogram"`` / ``"default-fixed"``) or
    ``"mixed: <a> N/M, <b> K/M"`` when sweeps used different methods.

    Sweeps are assumed to be in chronological order in the input list; the
    pooled per-burst table preserves that order so the UI shows bursts in
    the same sequence the user produced them.

    Args:
        sweeps: Chronologically ordered list of :class:`Sweep` objects.
            Voltage-clamp sweeps are ignored — burst analysis is meaningful
            only for current-clamp recordings.

    Returns:
        A 2-tuple ``(metrics, summary)`` of pre-formatted display dicts.
        Both are empty when no current-clamp sweep produced ≥2 spikes.
    """
    pooled: list[tuple[int, neuroclamp.BurstMetrics]] = []
    per_sweep_results: list[tuple[int, neuroclamp.BurstAnalysisResult]] = []
    total_window_ms = 0.0

    for sweep_idx, sweep in enumerate(sweeps):
        if sweep.clamp_mode != CURRENT_CLAMP:
            continue
        time_arr = sweep.time
        sweep_duration_ms = (
            float(time_arr[-1] - time_arr[0]) if len(time_arr) > 1 else 0.0
        )
        # Every CC sweep contributes to the duty-cycle denominator, not just
        # sweeps that fire enough spikes to run the burst analyzer.  Otherwise
        # a 10-sweep run where 2 fire would report a duty cycle as a fraction
        # of those 2 sweeps' duration, overstating the active-burst time.
        total_window_ms += sweep_duration_ms

        voltage_arr = sweep.voltage
        ap_result = neuroclamp.analyze_aps(time_arr, voltage_arr)
        if ap_result.spike_count < 2:
            continue
        analysis = neuroclamp.analyze_bursts(
            ap_result,
            total_duration_ms=sweep_duration_ms,
            _trace_end_time_ms=float(time_arr[-1]),
        )
        per_sweep_results.append((sweep_idx, analysis))
        pooled.extend((sweep_idx, b) for b in analysis.bursts)

    if not per_sweep_results:
        return [], {}

    metrics: list[dict[str, Any]] = []
    for i, (sweep_idx, burst) in enumerate(pooled):
        entry = _format_burst_dict(i, burst)
        entry["sweep_index"] = sweep_idx + 1
        metrics.append(entry)

    burst_count = sum(r.burst_count for _, r in per_sweep_results)
    unburst = sum(r.unburst_spike_count for _, r in per_sweep_results)
    spike_counts = [b.spike_count for _, b in pooled]
    mean_spikes = float(np.mean(spike_counts)) if spike_counts else None
    freq_values = [
        b.intra_burst_frequency
        for _, b in pooled
        if b.intra_burst_frequency is not None
    ]
    mean_freq = float(np.mean(freq_values)) if freq_values else None
    # Pool individual IBIs across all sweeps rather than averaging per-sweep
    # means.  IBIs aren't defined across sweep boundaries (the gap between
    # sweep N's last burst and sweep N+1's first isn't physiological), so
    # they're computed within each sweep and then concatenated.
    pooled_ibis: list[float] = []
    for _, r in per_sweep_results:
        for k in range(len(r.bursts) - 1):
            pooled_ibis.append(r.bursts[k + 1].start_time - r.bursts[k].end_time)
    mean_ibi = float(np.mean(pooled_ibis)) if pooled_ibis else None
    total_burst_ms = sum(b.duration for _, b in pooled)
    duty_cycle = (
        float(total_burst_ms / total_window_ms) if total_window_ms > 0 else None
    )

    # Median threshold across analyzed sweeps; method is a single label when
    # every sweep agreed, otherwise a "mixed: ..." breakdown.  This avoids
    # silently masking auto/fixed disagreement that would happen if we just
    # picked one sweep's threshold as representative.
    thresholds = [r.isi_threshold_ms for _, r in per_sweep_results]
    methods = [r.threshold_method for _, r in per_sweep_results]
    median_threshold = float(np.median(thresholds))
    unique_methods = sorted(set(methods))
    if len(unique_methods) == 1:
        method_label = unique_methods[0]
    else:
        method_label = "mixed: " + ", ".join(
            f"{m} {methods.count(m)}/{len(methods)}" for m in unique_methods
        )

    summary: dict[str, Any] = {
        "burst_count": str(burst_count),
        "unburst_spike_count": str(unburst),
        "mean_spikes_per_burst": _fmt_optional(mean_spikes, ".2f"),
        "mean_intra_burst_frequency": _fmt_optional(mean_freq, ".1f"),
        "mean_inter_burst_interval": _fmt_optional(mean_ibi, ".1f"),
        "duty_cycle": _fmt_optional(duty_cycle, ".3f"),
        "isi_threshold_ms": f"{median_threshold:.1f}",
        "threshold_method": method_label,
    }
    return metrics, summary


def _serialize_sfa_curve(curve: "neuroclamp.SFACurve") -> dict[str, Any]:
    """Serialize a single :class:`~neuroclamp.SFACurve` to a plain dict.

    Args:
        curve: The SFA curve to serialize.

    Returns:
        A dict with ``spike_indices``, ``instantaneous_frequencies``,
        ``adaptation_index``, and ``label`` keys suitable for UI state transfer.
    """
    return {
        "spike_indices": curve.spike_indices,
        "instantaneous_frequencies": curve.instantaneous_frequencies,
        "adaptation_index": curve.adaptation_index,
        "label": curve.label,
    }


def _build_phase_plane_data(sweeps: "list[Sweep]") -> dict[str, Any]:
    """Collect the current-clamp sweeps' traces for the phase-plane figure.

    Only sweeps that have a non-empty ``dvdt`` field are included.  Voltage
    clamp sweeps are silently skipped because their voltage is prescribed and
    dV/dt carries no physiological information.

    Args:
        sweeps: The current sweep list from SimulationState.

    Returns:
        A dict with a ``"sweeps"`` key whose value is a list of dicts, each
        containing ``"voltage"`` and ``"dvdt"`` (the sweep's own read-only
        arrays, not copies), ``"label"``, and ``"color"``.  Returns an empty
        dict when no eligible sweeps exist.
    """
    eligible = [
        {
            "voltage": s.voltage,
            "dvdt": s.dvdt,
            "label": s.label,
            "color": s.color,
        }
        for s in sweeps
        if s.clamp_mode == CURRENT_CLAMP and s.dvdt.size > 0
    ]
    return {"sweeps": eligible} if eligible else {}


def _compute_impedance_data(
    sweep: "Sweep",
    pre_stimulus_duration: float,
    stimulus_duration: float,
    start_frequency: float,
    end_frequency: float,
    area_cm2: "float | None",
) -> dict[str, Any]:
    """Serialize a chirp current-clamp sweep into impedance data for AnalysisState.

    Computes the FFT-based membrane impedance over the chirp's swept band via
    :func:`neuroclamp.analyze_impedance`, restricting the analysis to the chirp
    window ``[pre_stimulus_duration, pre_stimulus_duration + stimulus_duration]``
    (or to the whole recording when ``stimulus_duration`` is zero, matching the
    chirp builder).  Absolute MΩ values are used when the neuron declares a
    surface area, otherwise the per-area kΩ·cm² spectrum is reported.

    Args:
        sweep: The single current-clamp sweep produced by a chirp protocol;
            its ``stimulus`` field holds the injected current (µA/cm²).
        pre_stimulus_duration: Pre-stimulus padding before the chirp (ms).
        stimulus_duration: Duration of the chirp stimulus (ms); zero means the
            chirp fills the recording from ``pre_stimulus_duration`` onward.
        start_frequency: Chirp sweep start frequency in Hz.
        end_frequency: Chirp sweep end frequency in Hz.
        area_cm2: Membrane surface area in cm², or ``None`` when undeclared.

    Returns:
        On success, a dict with keys ``frequencies``, ``magnitude``, ``phase``
        (lists), ``resonance_frequency``, ``quality_factor`` (pre-formatted
        strings, ``"—"`` when there is no resonance), ``peak_impedance`` (the
        band-maximum ``|Z|`` as a pre-formatted string — always populated; for
        a resonant cell this is ``|Z(f_R)|``, otherwise the ≈ DC / input
        impedance), and ``units`` — plus a ``caption`` string when the profile
        was recovered from a spike-free sub-window rather than the full chirp
        window.  On failure, a dict with a single ``unavailable_reason`` key
        carrying a human-readable sentence.  Returns an empty dict only when the
        sweep itself is too short to attempt analysis.
    """
    time_arr = np.asarray(sweep.time, dtype=float)
    if len(time_arr) < 2:
        return {}
    voltage_arr = np.asarray(sweep.voltage, dtype=float)
    current_arr = np.asarray(sweep.stimulus, dtype=float)
    stim_start_ms = float(pre_stimulus_duration)
    stim_end_ms = (
        float(pre_stimulus_duration + stimulus_duration)
        if stimulus_duration > 0.0
        else float(time_arr[-1])
    )
    profile = neuroclamp.analyze_impedance(
        time_arr,
        voltage_arr,
        current_arr,
        stim_start_ms,
        stim_end_ms,
        start_frequency,
        end_frequency,
        area_cm2=area_cm2,
    )
    if profile is None:
        # impedance_unavailable_reason covers the cheap pre-FFT failures; if it
        # is silent, the FFT itself rejected the band (no stimulus power, too
        # few in-band bins after trimming) — fall back to a generic message.
        reason = (
            neuroclamp.impedance_unavailable_reason(
                time_arr,
                voltage_arr,
                current_arr,
                stim_start_ms,
                stim_end_ms,
                start_frequency,
                end_frequency,
            )
            or "the chirp produced too little usable signal in the swept band."
        )
        return {"unavailable_reason": reason}
    if profile.magnitude_mohm is not None:
        magnitude = profile.magnitude_mohm
        peak = profile.max_impedance_mohm
        units = "MΩ"
    else:
        magnitude = profile.magnitude
        peak = profile.max_impedance
        units = "kΩ·cm²"
    result: dict[str, Any] = {
        "frequencies": profile.frequencies,
        "magnitude": magnitude,
        "phase": profile.phase,
        "resonance_frequency": _fmt_optional(profile.resonance_frequency, ".2f"),
        "quality_factor": _fmt_optional(profile.quality_factor, ".2f"),
        "peak_impedance": _fmt_optional(peak, ".3g"),
        "units": units,
    }
    if profile.analyzed_window_ms is not None and profile.frequencies:
        result["caption"] = (
            f"Computed from a {profile.analyzed_window_ms:.0f} ms spike-free "
            f"segment of the chirp ({profile.frequencies[0]:.1f}–"
            f"{profile.frequencies[-1]:.1f} Hz)."
        )
    return result


def _compute_cc_multi_sweep_analysis(
    sweeps: "list[Sweep]",
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float,
    pre_stimulus_duration: float,
    stimulus_duration: float,
) -> "tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]":  # noqa: E501
    """Compute AP metrics, F-I, SFA, and hyperpolarization data from multi-sweep CC.

    Runs spike detection once per sweep and derives all outputs from those
    results, avoiding redundant :func:`analyze_aps` calls.

    When all current steps are negative (``max_stimulus <= 0``),
    hyperpolarization sag and rebound analysis is returned in place of F-I data
    (which is not meaningful for negative currents).

    Args:
        sweeps: Ordered list of :class:`Sweep` objects from the simulation.
        min_stimulus: Minimum injected current step (µA/cm²).
        max_stimulus: Maximum injected current step (µA/cm²).
        stimulus_step: Step size between current commands (µA/cm²).
        pre_stimulus_duration: Duration before the step begins (ms).
        stimulus_duration: Duration of the current step (ms).

    Returns:
        A 5-tuple ``(ap_metrics, ap_summary, fi_data, sfa_data, hyp_data)``
        where ``ap_metrics`` is a list of per-spike dicts (pooled and
        renumbered across all sweeps), ``ap_summary`` is an aggregate dict,
        ``fi_data`` is a serialized :class:`~neuroclamp.FIAnalysisResult` dict
        (empty when all steps are negative), ``sfa_data`` is a serialized SFA
        dict with one curve per sweep that had at least two spikes, and
        ``hyp_data`` is a serialized
        :class:`~neuroclamp.HyperpolarizationAnalysisResult` dict (empty when
        any step is positive).  ``ap_metrics`` and ``ap_summary`` are empty
        when no spikes are detected.
    """
    n_steps = round((max_stimulus - min_stimulus) / stimulus_step) + 1
    current_steps = list(np.linspace(min_stimulus, max_stimulus, n_steps))

    time_arr = sweeps[0].time
    stim_start = pre_stimulus_duration
    stim_end = pre_stimulus_duration + stimulus_duration

    # Run analyze_aps once per sweep; reuse results for both AP metrics and F-I.
    per_sweep_ap = [neuroclamp.analyze_aps(time_arr, s.voltage) for s in sweeps]

    # --- AP metrics (pooled across all sweeps) ---
    all_spikes = [spike for ap in per_sweep_ap for spike in ap.spikes]

    if all_spikes:
        ap_metrics: list[dict[str, Any]] = [
            _format_spike_dict(i, s) for i, s in enumerate(all_spikes)
        ]
        thresh_vals = [s.threshold_voltage for s in all_spikes]
        peak_vals = [s.peak_voltage for s in all_spikes]
        rise_vals = [s.rise_time for s in all_spikes]
        hw_vals = [s.half_width for s in all_spikes]
        ahp_vals = [s.ahp_depth for s in all_spikes if s.ahp_depth is not None]
        ap_summary: dict[str, Any] = {
            "spike_count": str(len(all_spikes)),
            "mean_threshold_voltage": f"{float(np.mean(thresh_vals)):.1f}",
            "mean_peak_voltage": f"{float(np.mean(peak_vals)):.1f}",
            "mean_rise_time": f"{float(np.mean(rise_vals)):.2f}",
            "mean_half_width": f"{float(np.mean(hw_vals)):.2f}",
            "mean_ahp_depth": (f"{float(np.mean(ahp_vals)):.1f}" if ahp_vals else "—"),
            # mean_isi and firing_rate omitted: shown per-sweep in the F-I curve.
        }
    else:
        ap_metrics = []
        ap_summary = {}

    # --- SFA data (one curve per sweep with >= 2 spikes) ---
    sfa_curves = [
        neuroclamp.compute_sfa(ap_result, label=f"{i_step:.1f} µA/cm²")
        for ap_result, i_step in zip(per_sweep_ap, current_steps)
    ]
    sfa_data: dict[str, Any] = {
        "curves": [_serialize_sfa_curve(c) for c in sfa_curves if c is not None]
    }
    if not sfa_data["curves"]:
        sfa_data = {}

    # Detect whether all steps are hyperpolarizing (negative).  When true,
    # F-I analysis is skipped in favor of sag/rebound analysis.
    is_hyperpolarizing = max_stimulus < 0.0

    # --- F-I / hyperpolarization data ---
    if len(sweeps) != len(current_steps):
        logger.warning(
            "Multi-sweep analysis skipped: %d sweeps but %d current steps derived "
            "from protocol (min=%.3g, max=%.3g, step=%.3g)",
            len(sweeps),
            len(current_steps),
            min_stimulus,
            max_stimulus,
            stimulus_step,
        )
        if ap_summary:
            ap_summary["rheobase"] = "—"
        return ap_metrics, ap_summary, {}, sfa_data, {}

    if is_hyperpolarizing:
        time_arr = sweeps[0].time
        sag_points: list[neuroclamp.SagPoint] = [
            _sag_point_from_ap_result(
                time_arr,
                s.voltage,
                ap_result,
                i_step,
                stim_start,
                stim_end,
            )
            for s, ap_result, i_step in zip(sweeps, per_sweep_ap, current_steps)
        ]
        sag_points.sort(key=lambda p: p.current_step)
        hyp_result = neuroclamp.HyperpolarizationAnalysisResult(points=sag_points)
        hyp_data: dict[str, Any] = {
            "current_steps": hyp_result.current_steps,
            "sag_amplitudes": hyp_result.sag_amplitudes,
            "rebound_spike_counts": hyp_result.rebound_spike_counts,
        }
        return ap_metrics, ap_summary, {}, sfa_data, hyp_data

    fi_points: list[neuroclamp.FIPoint] = [
        _fi_point_from_ap_result(ap_result, i_step, stim_start, stim_end)
        for ap_result, i_step in zip(per_sweep_ap, current_steps)
    ]

    fi_points.sort(key=lambda p: p.current_step)
    fi_result = neuroclamp.FIAnalysisResult(points=fi_points)
    rheobase = neuroclamp.estimate_rheobase(fi_result)
    fi_data: dict[str, Any] = {
        "current_steps": fi_result.current_steps,
        "mean_firing_rates": fi_result.mean_firing_rates,
        "initial_firing_rates": fi_result.initial_firing_rates,
        "steady_state_firing_rates": fi_result.steady_state_firing_rates,
    }
    if ap_summary:
        ap_summary["rheobase"] = f"{rheobase:.2f}" if rheobase is not None else "—"
    return ap_metrics, ap_summary, fi_data, sfa_data, {}


def _compute_iv_data(
    sweeps: "list[Sweep]",
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float,
    pre_stimulus_duration: float,
    stimulus_duration: float,
) -> "tuple[dict[str, Any], neuroclamp.IVAnalysisResult | None]":
    """Compute I-V analysis data from multi-sweep voltage clamp results.

    Derives voltage step values from the protocol parameters, extracts total
    current arrays from each sweep, and calls :func:`neuroclamp.analyze_iv`.
    The serialized dict is suitable for use as a Reflex state variable; the
    raw :class:`~neuroclamp.IVAnalysisResult` is also returned so callers can
    derive further analyses (e.g. the g-V curve) without re-running the
    simulation.

    Args:
        sweeps: Ordered list of :class:`Sweep` objects from the simulation.
        min_stimulus: Minimum voltage step command (mV).
        max_stimulus: Maximum voltage step command (mV).
        stimulus_step: Step size between voltage commands (mV).
        pre_stimulus_duration: Duration before the step begins (ms).
        stimulus_duration: Duration of the voltage step (ms).

    Returns:
        A 2-tuple ``(iv_data, iv_result)`` where *iv_data* is a dict with keys
        ``voltages``, ``peak_inward_currents``, ``peak_outward_currents``, and
        ``steady_state_currents`` (each a list of floats sorted by voltage) and
        *iv_result* is the underlying :class:`~neuroclamp.IVAnalysisResult`.
        Both are empty / ``None`` when fewer than two sweeps are provided or
        when the sweep count does not match the number of voltage steps.
    """
    if len(sweeps) < 2:
        return {}, None

    n_steps = round((max_stimulus - min_stimulus) / stimulus_step) + 1
    voltage_steps = list(np.linspace(min_stimulus, max_stimulus, n_steps))

    if len(sweeps) != len(voltage_steps):
        return {}, None

    time_arr = sweeps[0].time
    currents = [s.total_current for s in sweeps]

    stim_start = pre_stimulus_duration
    stim_end = pre_stimulus_duration + stimulus_duration

    iv_result = neuroclamp.analyze_iv(
        time_arr, currents, voltage_steps, stim_start, stim_end
    )
    iv_data: dict[str, Any] = {
        "voltages": iv_result.voltage_steps,
        "peak_inward_currents": iv_result.peak_inward_currents,
        "peak_outward_currents": iv_result.peak_outward_currents,
        "steady_state_currents": iv_result.steady_state_currents,
    }
    return iv_data, iv_result


def _compute_tau_v_data(
    sweeps: "list[Sweep]",
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float,
    pre_stimulus_duration: float,
    stimulus_duration: float,
) -> "dict[str, Any]":
    """Compute serialized τ-V analysis data from multi-sweep voltage clamp results.

    Derives voltage step values from the protocol parameters, extracts total
    current arrays from each sweep, and calls :func:`neuroclamp.analyze_tau_v`.
    The serialized dict is suitable for use as a Reflex state variable.

    Args:
        sweeps: Ordered list of :class:`Sweep` objects from the simulation.
        min_stimulus: Minimum voltage step command (mV).
        max_stimulus: Maximum voltage step command (mV).
        stimulus_step: Step size between voltage commands (mV).
        pre_stimulus_duration: Duration before the step begins (ms).
        stimulus_duration: Duration of the voltage step (ms).

    Returns:
        A dict with keys ``voltages``, ``tau_activation``,
        ``tau_inactivation``, ``tau_inactivation_slow``, and
        ``has_double_exp`` (each a list of floats / nullable floats / bools
        sorted by voltage), or an empty dict when fewer than two sweeps are
        available or the sweep count does not match the voltage steps.
    """
    if len(sweeps) < 2:
        return {}

    n_steps = round((max_stimulus - min_stimulus) / stimulus_step) + 1
    voltage_steps = list(np.linspace(min_stimulus, max_stimulus, n_steps))

    if len(sweeps) != len(voltage_steps):
        return {}

    time_arr = sweeps[0].time
    currents = [s.total_current for s in sweeps]

    stim_start = pre_stimulus_duration
    stim_end = pre_stimulus_duration + stimulus_duration

    tau_v_result = neuroclamp.analyze_tau_v(
        time_arr, currents, voltage_steps, stim_start, stim_end
    )

    if not tau_v_result.points:
        return {}

    return {
        "voltages": tau_v_result.voltage_steps,
        "tau_activation": tau_v_result.tau_activation_values,
        "tau_inactivation": tau_v_result.tau_inactivation_values,
        "tau_inactivation_slow": tau_v_result.tau_inactivation_slow_values,
        "has_double_exp": [p.inactivation_is_double for p in tau_v_result.points],
    }


def _compute_gv_data(
    iv_result: "neuroclamp.IVAnalysisResult",
    reversal_potential: float,
) -> "dict[str, Any]":
    """Compute g-V analysis data from an I-V result and a reversal potential.

    Calls :func:`neuroclamp.compute_gv` to derive normalized conductance and fit
    a Boltzmann sigmoid.  A dense voltage array (:data:`_BOLTZMANN_FIT_POINTS` points)
    spanning the range of included steps is pre-computed so the plotting
    function can draw a smooth fit curve without importing scipy.

    Args:
        iv_result: Pre-computed I-V analysis result.
        reversal_potential: Reversal potential for the dominant inward current
            carrier (mV), used to compute driving force at each step.

    Returns:
        A dict with keys ``voltages``, ``g_normalized``,
        ``reversal_potential``, ``boltzmann_converged``, ``v_half``, ``k``,
        ``fit_voltages``, and ``fit_g_normalized``.  Returns an empty dict when
        no valid conductance points can be extracted.
    """
    gv_result = neuroclamp.compute_gv(iv_result, reversal_potential)
    if not gv_result.points:
        return {}

    fit = gv_result.boltzmann
    fit_voltages: list[float] = []
    fit_gn: list[float] = []
    if fit.converged and len(gv_result.voltage_steps) >= 2:
        v_min = min(gv_result.voltage_steps)
        v_max = max(gv_result.voltage_steps)
        v_arr = np.linspace(v_min, v_max, _BOLTZMANN_FIT_POINTS)
        fit_voltages = v_arr.tolist()
        fit_gn = [float(neuroclamp.boltzmann(v, fit.v_half, fit.k)) for v in v_arr]

    return {
        "voltages": gv_result.voltage_steps,
        "g_normalized": gv_result.g_normalized_values,
        "reversal_potential": gv_result.reversal_potential,
        "boltzmann_converged": fit.converged,
        "v_half": fit.v_half,
        "k": fit.k,
        "fit_voltages": fit_voltages,
        "fit_g_normalized": fit_gn,
    }


def _compute_inactivation_data(
    iv_result: "neuroclamp.IVAnalysisResult",
) -> "dict[str, Any]":
    """Compute steady-state inactivation (h∞) data from an I-V result.

    Calls :func:`neuroclamp.compute_inactivation` to derive normalized
    availability per conditioning prepulse and fit a decreasing Boltzmann
    sigmoid.  A dense prepulse-voltage array (:data:`_BOLTZMANN_FIT_POINTS` points)
    spanning the range of measured prepulses is pre-computed so the plotting
    function can draw a smooth fit curve without importing scipy.  Because the
    fitted ``k`` is positive but the curve is decreasing, the dense curve is
    evaluated as ``boltzmann(V, v_half, -k)``.

    Args:
        iv_result: Pre-computed I-V analysis result whose stimulus window is the
            two-pulse protocol's fixed test pulse, with one point per
            conditioning prepulse voltage.

    Returns:
        A dict with keys ``prepulse_voltages``, ``h_normalized``,
        ``boltzmann_converged``, ``v_half``, ``k``, ``fit_voltages``, and
        ``fit_h_normalized``.  Returns an empty dict when *iv_result* has no
        points.
    """
    result = neuroclamp.compute_inactivation(iv_result)
    if not result.points:
        return {}

    fit = result.boltzmann
    fit_voltages: list[float] = []
    fit_h: list[float] = []
    if fit.converged and len(result.prepulse_voltages) >= 2:
        v_min = min(result.prepulse_voltages)
        v_max = max(result.prepulse_voltages)
        v_arr = np.linspace(v_min, v_max, _BOLTZMANN_FIT_POINTS)
        fit_voltages = v_arr.tolist()
        fit_h = [float(neuroclamp.boltzmann(v, fit.v_half, -fit.k)) for v in v_arr]

    return {
        "prepulse_voltages": result.prepulse_voltages,
        "h_normalized": result.h_normalized_values,
        "boltzmann_converged": fit.converged,
        "v_half": fit.v_half,
        "k": fit.k,
        "fit_voltages": fit_voltages,
        "fit_h_normalized": fit_h,
    }
