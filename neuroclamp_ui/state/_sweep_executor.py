"""Synchronous sweep executor for SimulationState.

Owns ``_SimResult`` (the data carrier) and ``_compute_simulation`` (the loop
that runs single- or multi-sweep current/voltage clamp simulations and
dispatches all post-hoc analysis).  Designed for thread-executor use: no
Reflex state mutation, no UI dependencies beyond figure building and the
side-channel trace store.
"""

import dataclasses
import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

import neuroclamp
import neuroclamp.channels
from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    INACTIVATION_PROTOCOL,
    VOLTAGE_CLAMP,
)
from neuroclamp_ui import constants
from neuroclamp_ui.api import traces
from neuroclamp_ui.plotting import (
    TraceVisibility,
    build_fi_figure,
    build_figure,
    build_gv_figure,
    build_hyperpolarization_figure,
    build_impedance_figure,
    build_inactivation_figure,
    build_iv_figure,
    build_phase_plane_figure,
    build_sfa_figure,
    build_tau_v_figure,
)
from neuroclamp_ui.state._analysis_format import (
    _build_phase_plane_data,
    _compute_burst_data,
    _compute_ca_transient_data,
    _compute_cc_multi_sweep_analysis,
    _compute_gv_data,
    _compute_impedance_data,
    _compute_inactivation_data,
    _compute_iv_data,
    _compute_multi_sweep_burst_data,
    _compute_multi_sweep_ca_transient_data,
    _compute_tau_v_data,
    _fmt_optional,
    _format_spike_dict,
    _serialize_sfa_curve,
)
from neuroclamp_ui.sweep import Sweep

logger = logging.getLogger(__name__)

#: A ``build_*_figure`` function and the analysis data it takes.
_FigureSource = tuple[Callable[[dict[str, Any]], go.Figure], dict[str, Any]]


@dataclasses.dataclass(frozen=True)
class _AnalysisFigures:
    """The analysis figures of one run, as Plotly JSON ready for the browser.

    Each field is the JSON-native dict Reflex sends for a Plotly figure (the
    output of :func:`_figure_json`), so applying it to state needs no further
    work on the event loop.  An empty dict means the run has no such figure.
    Each field ``x`` is applied to the :class:`AnalysisState` var
    ``x_figure``.

    Attributes:
        fi: F-I curve.
        iv: I-V curve.
        gv: g-V curve with its Boltzmann fit.
        inactivation: Steady-state inactivation (h∞) curve.
        tau_v: τ-V curve.
        hyperpolarization: Sag and rebound figure.
        sfa: Spike-frequency adaptation figure.
        phase_plane: V vs dV/dt phase plane.
        impedance: Chirp impedance profile.
    """

    fi: dict[str, Any] = dataclasses.field(default_factory=dict)
    iv: dict[str, Any] = dataclasses.field(default_factory=dict)
    gv: dict[str, Any] = dataclasses.field(default_factory=dict)
    inactivation: dict[str, Any] = dataclasses.field(default_factory=dict)
    tau_v: dict[str, Any] = dataclasses.field(default_factory=dict)
    hyperpolarization: dict[str, Any] = dataclasses.field(default_factory=dict)
    sfa: dict[str, Any] = dataclasses.field(default_factory=dict)
    phase_plane: dict[str, Any] = dataclasses.field(default_factory=dict)
    impedance: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _SimResult:
    """Output of a complete simulation run, ready to apply to state.

    Produced by :func:`_compute_simulation` and consumed by
    :meth:`SimulationState._do_apply_simulation`.  All fields have
    empty defaults so callers only set what is relevant for the current
    clamp mode.
    """

    sweeps: list[Sweep]
    sim_token: str
    iv_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    gv_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    tau_v_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    inactivation_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    ap_metrics: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    ap_summary: dict[str, Any] = dataclasses.field(default_factory=dict)
    ap_is_multi_sweep: bool = False
    ca_transient_metrics: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    ca_transient_summary: dict[str, Any] = dataclasses.field(default_factory=dict)
    burst_metrics: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    burst_summary: dict[str, Any] = dataclasses.field(default_factory=dict)
    fi_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    sfa_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    hyperpolarization_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Input to the phase-plane figure only; it is not applied to state, so the
    # full V and dV/dt traces are never sent to the browser.
    phase_plane_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    impedance_data: dict[str, Any] = dataclasses.field(default_factory=dict)
    analysis_figures: _AnalysisFigures = dataclasses.field(
        default_factory=_AnalysisFigures
    )
    # Where the run's time went, for the "Simulation complete" log line.
    backend: str = ""
    simulation_ms: float = 0.0
    figure_ms: float = 0.0
    total_ms: float = 0.0


@dataclasses.dataclass
class _PhaseTimes:
    """Milliseconds spent in each phase of :func:`_compute_simulation`.

    Attributes:
        simulation_ms: Running the simulation itself.
        figure_ms: Building the trace and analysis figures and storing the
            trace figure.
    """

    simulation_ms: float = 0.0
    figure_ms: float = 0.0


def _compute_simulation(
    neuron: "neuroclamp.Neuron",
    protocols: "list[tuple[np.ndarray, str]]",
    mode: str,
    stored_traces: "list[Sweep]",
    show_hover: bool,
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float,
    pre_stimulus_duration: float,
    stimulus_duration: float,
    protocol_type: str = "",
    start_frequency: float = 0.0,
    end_frequency: float = 0.0,
) -> _SimResult:
    """Run the simulation synchronously and compute all analysis.

    Designed to be called via ``run_in_executor`` in production (no state
    mutation) and directly in tests.  Raises :exc:`ValueError` on invalid
    protocol parameters so the caller can propagate the error to
    :attr:`~SimulationState.error_message`.

    The result also records which backend ran and how long the simulation,
    the figure and the whole call took, so the caller can report where the
    time went.

    Args:
        neuron: Built neuron model.
        protocols: List of ``(stimulus_array, label)`` tuples from
            :meth:`~neuroclamp_ui.state.protocol.ProtocolState._build_protocols`.
        mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        stored_traces: Snapshot of current stored traces for figure building.
        show_hover: Whether hover tooltips are enabled.
        min_stimulus: Minimum stimulus value for analysis range.
        max_stimulus: Maximum stimulus value for analysis range.
        stimulus_step: Stimulus step size for analysis range.
        pre_stimulus_duration: Pre-stimulus duration (ms) for analysis windows.
        stimulus_duration: Stimulus duration (ms) for analysis windows.
        protocol_type: Protocol-type name (e.g. ``"Step"``,
            :data:`~neuroclamp.constants.CHIRP_PROTOCOL`).  Used to decide which
            protocol-specific analyses to run.
        start_frequency: Chirp sweep start frequency (Hz); only used for the
            chirp protocol.
        end_frequency: Chirp sweep end frequency (Hz); only used for the chirp
            protocol.

    Returns:
        A :class:`_SimResult` containing sweeps, figure token, all analysis
        data, and phase timings, ready for
        :meth:`~SimulationState._do_apply_simulation`.
    """
    start = time.perf_counter()
    backend = neuroclamp.resolve_backend(neuron, constants.SIMULATION_BACKEND)
    times = _PhaseTimes()
    result = _simulate_and_analyze(
        neuron,
        protocols,
        mode,
        stored_traces,
        show_hover,
        min_stimulus,
        max_stimulus,
        stimulus_step,
        pre_stimulus_duration,
        stimulus_duration,
        protocol_type,
        start_frequency,
        end_frequency,
        backend=backend,
        times=times,
    )
    figure_start = time.perf_counter()
    analysis_figures = _build_analysis_figures(result)
    times.figure_ms += (time.perf_counter() - figure_start) * 1000.0
    return dataclasses.replace(
        result,
        analysis_figures=analysis_figures,
        backend=backend,
        simulation_ms=times.simulation_ms,
        figure_ms=times.figure_ms,
        total_ms=(time.perf_counter() - start) * 1000.0,
    )


def _figure_json(fig: go.Figure) -> dict[str, Any]:
    """Serialize a Plotly figure to the JSON-native dict sent to the browser.

    This is the same document Reflex's own Figure serializer produces, so a
    state var holding it renders exactly as the figure itself would.

    Args:
        fig: The figure to serialize.

    Returns:
        The figure as a dict of JSON types, with ``data`` and ``layout`` keys.
    """
    return json.loads(pio.to_json(fig))


def _build_one_figure(
    name: str, builder: Callable[[dict[str, Any]], go.Figure], data: dict[str, Any]
) -> dict[str, Any]:
    """Build and serialize one analysis figure, or return ``{}`` if it fails.

    A failing figure is logged and left empty, so one plotting error costs that
    figure alone rather than the whole run.

    Args:
        name: The figure's name, for the log message.
        builder: The ``build_*_figure`` function for the figure.
        data: The serialized analysis data the builder takes.

    Returns:
        The figure as Plotly JSON, or ``{}`` when the builder raised.
    """
    try:
        return _figure_json(builder(data))
    except Exception:
        logger.exception("Could not build the %s figure", name)
        return {}


def _build_analysis_figures(result: _SimResult) -> _AnalysisFigures:
    """Build the analysis figures of a run, serialized for the browser.

    Runs in the executor thread next to the trace figure, so neither building
    the Plotly figures nor serializing them happens on the event loop.  A
    figure whose analysis data is empty is left as ``{}``.

    Args:
        result: The run's simulation and analysis results.

    Returns:
        The run's analysis figures as Plotly JSON.
    """
    sources: dict[str, _FigureSource] = {
        "fi": (build_fi_figure, result.fi_data),
        "iv": (build_iv_figure, result.iv_data),
        "gv": (build_gv_figure, result.gv_data),
        "inactivation": (build_inactivation_figure, result.inactivation_data),
        "tau_v": (build_tau_v_figure, result.tau_v_data),
        "hyperpolarization": (
            build_hyperpolarization_figure,
            result.hyperpolarization_data,
        ),
        "sfa": (build_sfa_figure, result.sfa_data),
        "phase_plane": (build_phase_plane_figure, result.phase_plane_data),
    }
    figures = {
        name: _build_one_figure(name, builder, data)
        for name, (builder, data) in sources.items()
        if data
    }
    # An impedance dict that carries only an ``unavailable_reason`` has no
    # profile to plot.
    if "frequencies" in result.impedance_data:
        figures["impedance"] = _build_one_figure(
            "impedance", build_impedance_figure, result.impedance_data
        )
    return _AnalysisFigures(**figures)


def _simulate_and_analyze(
    neuron: "neuroclamp.Neuron",
    protocols: "list[tuple[np.ndarray, str]]",
    mode: str,
    stored_traces: "list[Sweep]",
    show_hover: bool,
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float,
    pre_stimulus_duration: float,
    stimulus_duration: float,
    protocol_type: str = "",
    start_frequency: float = 0.0,
    end_frequency: float = 0.0,
    *,
    backend: Literal["python", "rust"],
    times: _PhaseTimes,
) -> _SimResult:
    """Do the work of :func:`_compute_simulation`: simulate, plot, and analyze.

    Args:
        neuron: Built neuron model.
        protocols: List of ``(stimulus_array, label)`` tuples from
            :meth:`~neuroclamp_ui.state.protocol.ProtocolState._build_protocols`.
        mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        stored_traces: Snapshot of current stored traces for figure building.
        show_hover: Whether hover tooltips are enabled.
        min_stimulus: Minimum stimulus value for analysis range.
        max_stimulus: Maximum stimulus value for analysis range.
        stimulus_step: Stimulus step size for analysis range.
        pre_stimulus_duration: Pre-stimulus duration (ms) for analysis windows.
        stimulus_duration: Stimulus duration (ms) for analysis windows.
        protocol_type: Protocol-type name (e.g. ``"Step"``,
            :data:`~neuroclamp.constants.CHIRP_PROTOCOL`).  Used to decide which
            protocol-specific analyses to run.
        start_frequency: Chirp sweep start frequency (Hz); only used for the
            chirp protocol.
        end_frequency: Chirp sweep end frequency (Hz); only used for the chirp
            protocol.
        backend: The resolved simulation backend.
        times: Filled in with the time spent simulating and building the
            figure.

    Returns:
        A :class:`_SimResult` containing sweeps, figure token, and all
        analysis data, without timings.
    """
    if mode == CURRENT_CLAMP:
        sim_fn = neuroclamp.simulate_current_clamp
        batch_fn = neuroclamp.simulate_current_clamp_batch
    else:
        sim_fn = neuroclamp.simulate_voltage_clamp
        batch_fn = neuroclamp.simulate_voltage_clamp_batch
    is_multi = len(protocols) > 1

    if is_multi:
        start = time.perf_counter()
        results = list(batch_fn(neuron, [p for p, _ in protocols], backend=backend))
        times.simulation_ms = (time.perf_counter() - start) * 1000.0
        new_sweeps: list[Sweep] = []
        for sweep_result, (protocol, label) in zip(results, protocols, strict=True):
            color_index = len(new_sweeps) % len(constants.SWEEP_COLORS)
            new_sweeps.append(
                Sweep.from_result(
                    sweep_result,
                    protocol,
                    label,
                    constants.SWEEP_COLORS[color_index],
                    mode,
                )
            )

        start = time.perf_counter()
        fig = build_figure(
            current_sweeps=new_sweeps,
            visibility=TraceVisibility(),
            clamp_mode=mode,
            stored_traces=stored_traces,
            show_hover=show_hover,
        )
        sim_token = uuid.uuid4().hex
        traces.put(sim_token, fig)
        times.figure_ms = (time.perf_counter() - start) * 1000.0

        if mode == VOLTAGE_CLAMP:
            iv_data, iv_result = _compute_iv_data(
                new_sweeps,
                min_stimulus,
                max_stimulus,
                stimulus_step,
                pre_stimulus_duration,
                stimulus_duration,
            )
            gv_data: dict[str, Any] = {}
            tau_v_data: dict[str, Any] = {}
            inactivation_data: dict[str, Any] = {}
            if protocol_type == INACTIVATION_PROTOCOL:
                # For the two-pulse protocol the swept command voltage is the
                # conditioning prepulse, not the test voltage, so the g-V and
                # τ-V analyses (which assume the swept voltage *is* the test
                # voltage) would be meaningless — skip them and run the
                # steady-state inactivation (h∞) analysis instead.
                if iv_result is not None:
                    inactivation_data = _compute_inactivation_data(iv_result)
            elif iv_result is not None:
                # Pick the first *gated* Na⁺ channel — the leak channel "NaL"
                # also has NernstSpec(SODIUM) but has no gating variables, so
                # filtering on gating_variables avoids feeding E_NaL into the
                # G-V analysis if a future preset listed NaL before Na.
                na_channel = next(
                    (
                        ch
                        for ch in neuron.channels
                        if isinstance(ch.reversal_spec, neuroclamp.channels.NernstSpec)
                        and ch.reversal_spec.species
                        is neuroclamp.channels.IonSpecies.SODIUM
                        and ch.gating_variables
                    ),
                    None,
                )
                if na_channel is not None:
                    gv_data = _compute_gv_data(
                        iv_result, na_channel.reversal_potential(neuron)
                    )
                tau_v_data = _compute_tau_v_data(
                    new_sweeps,
                    min_stimulus,
                    max_stimulus,
                    stimulus_step,
                    pre_stimulus_duration,
                    stimulus_duration,
                )
            ms_ca_metrics, ms_ca_summary = _compute_multi_sweep_ca_transient_data(
                new_sweeps
            )
            return _SimResult(
                sweeps=new_sweeps,
                sim_token=sim_token,
                iv_data=iv_data,
                gv_data=gv_data,
                tau_v_data=tau_v_data,
                inactivation_data=inactivation_data,
                ca_transient_metrics=ms_ca_metrics,
                ca_transient_summary=ms_ca_summary,
            )

        ms_metrics, ms_summary, ms_fi, ms_sfa, ms_hyp = (
            _compute_cc_multi_sweep_analysis(
                new_sweeps,
                min_stimulus,
                max_stimulus,
                stimulus_step,
                pre_stimulus_duration,
                stimulus_duration,
            )
        )
        ms_ca_metrics, ms_ca_summary = _compute_multi_sweep_ca_transient_data(
            new_sweeps
        )
        ms_burst_metrics, ms_burst_summary = _compute_multi_sweep_burst_data(new_sweeps)
        return _SimResult(
            sweeps=new_sweeps,
            sim_token=sim_token,
            ap_metrics=ms_metrics,
            ap_summary=ms_summary,
            ap_is_multi_sweep=True,
            ca_transient_metrics=ms_ca_metrics,
            ca_transient_summary=ms_ca_summary,
            burst_metrics=ms_burst_metrics,
            burst_summary=ms_burst_summary,
            fi_data=ms_fi,
            sfa_data=ms_sfa,
            hyperpolarization_data=ms_hyp,
            phase_plane_data=_build_phase_plane_data(new_sweeps),
        )

    # Single sweep
    stimulus, _ = protocols[0]
    start = time.perf_counter()
    result = sim_fn(neuron, stimulus, backend=backend)
    times.simulation_ms = (time.perf_counter() - start) * 1000.0
    sweep = Sweep.from_result(result, stimulus, "", "", mode)

    start = time.perf_counter()
    fig = build_figure(
        current_sweeps=[sweep],
        visibility=TraceVisibility(),
        clamp_mode=mode,
        stored_traces=stored_traces,
        show_hover=show_hover,
    )
    sim_token = uuid.uuid4().hex
    traces.put(sim_token, fig)
    times.figure_ms = (time.perf_counter() - start) * 1000.0

    if mode == CURRENT_CLAMP:
        ap_result = neuroclamp.analyze_aps_from_result(result)
        sfa_curve = neuroclamp.compute_sfa(ap_result)
        ca_metrics, ca_summary = _compute_ca_transient_data(result)
        burst_metrics, burst_summary = _compute_burst_data(
            ap_result, np.asarray(result["time"])
        )
        # The chirp protocol is always a single-sweep current clamp, so the
        # impedance analysis only needs to be wired into this branch.
        impedance_data = (
            _compute_impedance_data(
                sweep,
                pre_stimulus_duration,
                stimulus_duration,
                start_frequency,
                end_frequency,
                neuron.area_cm2,
            )
            if protocol_type == CHIRP_PROTOCOL
            else {}
        )
        return _SimResult(
            sweeps=[sweep],
            sim_token=sim_token,
            ap_metrics=[_format_spike_dict(s.index, s) for s in ap_result.spikes],
            ap_summary={
                "spike_count": str(ap_result.spike_count),
                "mean_threshold_voltage": _fmt_optional(
                    ap_result.mean_threshold_voltage, ".1f"
                ),
                "mean_peak_voltage": _fmt_optional(ap_result.mean_peak_voltage, ".1f"),
                "mean_rise_time": _fmt_optional(ap_result.mean_rise_time, ".2f"),
                "mean_half_width": _fmt_optional(ap_result.mean_half_width, ".2f"),
                "mean_ahp_depth": _fmt_optional(ap_result.mean_ahp_depth, ".1f"),
                "mean_isi": _fmt_optional(ap_result.mean_isi, ".1f"),
                "firing_rate": _fmt_optional(ap_result.firing_rate, ".1f"),
                "adaptation_index": (
                    f"{sfa_curve.adaptation_index:.2f}"
                    if sfa_curve is not None
                    else "—"
                ),
                "rheobase": (
                    f"≤ {min_stimulus:.2f}" if ap_result.spike_count >= 1 else "—"
                ),
            },
            ca_transient_metrics=ca_metrics,
            ca_transient_summary=ca_summary,
            burst_metrics=burst_metrics,
            burst_summary=burst_summary,
            sfa_data=(
                {"curves": [_serialize_sfa_curve(sfa_curve)]}
                if sfa_curve is not None
                else {}
            ),
            phase_plane_data=_build_phase_plane_data([sweep]),
            impedance_data=impedance_data,
        )

    # Single VC sweep — IV/GV require multi-sweep, but calcium transients can
    # still appear (e.g. a depolarizing VC step opens Ca channels).
    ca_metrics, ca_summary = _compute_ca_transient_data(result)
    return _SimResult(
        sweeps=[sweep],
        sim_token=sim_token,
        ca_transient_metrics=ca_metrics,
        ca_transient_summary=ca_summary,
    )
