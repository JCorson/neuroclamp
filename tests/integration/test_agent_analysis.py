"""End-to-end tests of the agent analysis tools against direct library calls."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from neuroclamp import (
    IVAnalysisResult,
    analyze_aps_from_result,
    analyze_bursts_from_result,
    analyze_fi,
    analyze_hyperpolarization,
    analyze_impedance,
    analyze_iv,
    analyze_passive_properties,
    compute_gv,
    compute_sfa,
    estimate_rheobase,
    run_membrane_test,
)
from neuroclamp.analysis import compute_inactivation
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CORTICAL_PYRAMIDAL,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    PURKINJE,
    REPETITIVE_FIRING,
    SQUID_GIANT_AXON,
    STEADY_STATE_INACTIVATION,
    THALAMIC_RELAY,
)
from neuroclamp.presets import carries_sodium
from neuroclamp_agent import (
    RunRecord,
    RunSummary,
    ToolError,
    ap_metrics,
    burst_metrics,
    default_registry,
    fi_curve,
    gv_curve,
    hyperpolarization,
    impedance,
    inactivation,
    iv_curve,
    membrane_test,
    passive_properties,
    run_current_clamp,
    run_voltage_clamp,
    sfa,
    to_jsonable,
    trace_summary,
)

_PRESETS = [SQUID_GIANT_AXON, CORTICAL_PYRAMIDAL]


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Give each test an empty run registry.

    Yields:
        Nothing.
    """
    default_registry().clear()
    yield
    default_registry().clear()


def _window(record: RunRecord) -> tuple[float, float]:
    """Return the stimulus window of a run.

    Args:
        record: The run.

    Returns:
        Start and end of the stimulus in ms.
    """
    params = record.summary.spec.protocol_params
    start = params["pre_stimulus_duration"]
    return start, start + params["stimulus_duration"]


def _run(summary: RunSummary | ToolError) -> RunRecord:
    """Return the stored record of a successful run.

    Args:
        summary: What a run tool returned.

    Returns:
        The stored run.
    """
    assert isinstance(summary, RunSummary), summary
    record = default_registry().get(summary.run_id)
    assert record is not None
    return record


@pytest.mark.parametrize("neuron", _PRESETS)
def test_ap_metrics_match_the_library(neuron: str) -> None:
    """The tool reports the library's AP measurements of a repetitive sweep.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_current_clamp(neuron, REPETITIVE_FIRING))
    expected = analyze_aps_from_result(record.results[0])

    result = ap_metrics(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.spike_count == expected.spike_count > 1
    assert result.mean_threshold_mv == pytest.approx(expected.mean_threshold_voltage)
    assert result.mean_peak_mv == pytest.approx(expected.mean_peak_voltage)
    assert result.mean_rise_time_ms == pytest.approx(expected.mean_rise_time)
    assert result.mean_half_width_ms == pytest.approx(expected.mean_half_width)
    assert result.mean_ahp_minimum_mv == pytest.approx(expected.mean_ahp_depth)
    assert result.mean_isi_ms == pytest.approx(expected.mean_isi)
    assert result.firing_rate_hz == pytest.approx(expected.firing_rate)
    to_jsonable(result)


def test_ap_metrics_of_a_single_action_potential() -> None:
    """A single spike has a shape but no firing rate."""
    record = _run(run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL))
    expected = analyze_aps_from_result(record.results[0])

    result = ap_metrics(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.spike_count == 1
    assert result.mean_half_width_ms == pytest.approx(expected.mean_half_width)
    assert result.firing_rate_hz is None


@pytest.mark.parametrize("neuron", _PRESETS)
def test_sfa_matches_the_library(neuron: str) -> None:
    """The adaptation index is that of ``compute_sfa``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_current_clamp(neuron, REPETITIVE_FIRING))
    curve = compute_sfa(analyze_aps_from_result(record.results[0]))
    assert curve is not None

    result = sfa(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.selected.adaptation_index == pytest.approx(curve.adaptation_index)
    assert result.selected.first_instantaneous_frequency_hz == pytest.approx(
        curve.instantaneous_frequencies[0]
    )


def test_burst_metrics_find_no_bursts_in_tonic_firing() -> None:
    """The squid axon's regular train is not bursting."""
    record = _run(run_current_clamp(SQUID_GIANT_AXON, REPETITIVE_FIRING))
    expected = analyze_bursts_from_result(record.results[0])

    result = burst_metrics(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.selected.burst_count == expected.burst_count == 0
    assert result.selected.unburst_spike_count == expected.unburst_spike_count


def test_burst_metrics_match_the_library_on_a_rebound_burst() -> None:
    """The thalamic relay cell's rebound after hyperpolarization is analyzed."""
    record = _run(run_current_clamp(THALAMIC_RELAY, HYPERPOLARIZATION_STEPS))

    result = burst_metrics(record.summary.run_id, per_sweep=True)

    assert not isinstance(result, ToolError), result
    selected = result.selected.sweep_index
    expected = analyze_bursts_from_result(record.results[selected])
    assert result.selected.burst_count == expected.burst_count >= 1
    params = record.summary.spec.protocol_params
    step_end_ms = params["pre_stimulus_duration"] + params["stimulus_duration"]
    assert result.selected.burst_start_times_ms[0] > step_end_ms
    assert result.selected.mean_spikes_per_burst == pytest.approx(
        expected.mean_spikes_per_burst
    )
    assert result.selected.isi_threshold_ms == pytest.approx(expected.isi_threshold_ms)
    assert result.per_sweep is not None
    assert len(result.per_sweep) == record.summary.sweep_count
    to_jsonable(result)


def test_spiking_tool_rejects_a_voltage_clamp_run() -> None:
    """A real voltage-clamp run is incompatible with AP analysis."""
    summary = run_voltage_clamp(SQUID_GIANT_AXON, IV_CURVE)
    assert isinstance(summary, RunSummary)

    error = ap_metrics(summary.run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert ACTION_POTENTIAL in error.suggested_protocol_presets


def test_analysis_reports_a_dropped_run() -> None:
    """A run that is no longer stored gives ``unknown_run``."""
    summary = run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL)
    assert isinstance(summary, RunSummary)
    default_registry().clear()

    error = ap_metrics(summary.run_id)

    assert isinstance(error, ToolError)
    assert error.error == "unknown_run"


def test_tools_do_not_modify_the_stored_traces() -> None:
    """Analyzing a run leaves its traces as they were."""
    record = _run(run_current_clamp(CORTICAL_PYRAMIDAL, REPETITIVE_FIRING))
    before = record.results[0]["voltage"].copy()

    ap_metrics(record.summary.run_id, per_sweep=True)
    sfa(record.summary.run_id, include_frequencies=True)
    burst_metrics(record.summary.run_id)

    np.testing.assert_array_equal(record.results[0]["voltage"], before)


@pytest.mark.parametrize("neuron", _PRESETS)
def test_fi_curve_matches_the_library(neuron: str) -> None:
    """Points and rheobase equal those of ``analyze_fi``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_current_clamp(neuron, FI_CURVE))
    levels = [float(sweep.stimulus or 0.0) for sweep in record.summary.sweeps]
    expected = analyze_fi(
        record.results[0]["time"],
        [result["voltage"] for result in record.results],
        levels,
        *_window(record),
    )

    result = fi_curve(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.rheobase_ua_per_cm2 == estimate_rheobase(expected)
    assert result.rheobase_ua_per_cm2 is not None
    assert [p.current_ua_per_cm2 for p in result.points] == [
        p.current_step for p in expected.points
    ]
    assert [p.spike_count for p in result.points] == [
        p.spike_count for p in expected.points
    ]
    for got, want in zip(result.points, expected.points):
        assert got.mean_firing_rate_hz == pytest.approx(want.mean_firing_rate)
    to_jsonable(result)


@pytest.mark.parametrize("neuron", [CORTICAL_PYRAMIDAL, THALAMIC_RELAY])
def test_hyperpolarization_matches_the_library(neuron: str) -> None:
    """Sag and rebound equal those of ``analyze_hyperpolarization``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_current_clamp(neuron, HYPERPOLARIZATION_STEPS))
    levels = [float(sweep.stimulus or 0.0) for sweep in record.summary.sweeps]
    expected = analyze_hyperpolarization(
        record.results[0]["time"],
        [result["voltage"] for result in record.results],
        levels,
        *_window(record),
    )

    result = hyperpolarization(record.summary.run_id, per_sweep=True)

    assert not isinstance(result, ToolError), result
    assert result.per_sweep is not None
    assert [p.sag_amplitude_mv for p in result.per_sweep] == pytest.approx(
        expected.sag_amplitudes
    )
    assert [p.rebound_spike_count for p in result.per_sweep] == (
        expected.rebound_spike_counts
    )
    assert result.largest_sag.sag_amplitude_mv == pytest.approx(
        max(expected.sag_amplitudes)
    )


def test_thalamic_relay_fires_rebound_spikes() -> None:
    """The thalamic relay cell's rebound shows up in the summary."""
    record = _run(run_current_clamp(THALAMIC_RELAY, HYPERPOLARIZATION_STEPS))

    result = hyperpolarization(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.max_rebound_spike_count >= 1
    assert result.current_at_max_rebound_ua_per_cm2 is not None


@pytest.mark.parametrize("neuron", _PRESETS)
def test_passive_properties_match_the_library(neuron: str) -> None:
    """A subthreshold step gives the measurement of ``analyze_passive_properties``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(
        run_current_clamp(
            neuron,
            pre_stimulus_duration=10.0,
            stimulus_duration=100.0,
            post_stimulus_duration=20.0,
            min_stimulus=-1.0,
            max_stimulus=-1.0,
            stimulus_step=0.0,
        )
    )
    expected = analyze_passive_properties(
        record.results[0]["time"],
        record.results[0]["voltage"],
        -1.0,
        *_window(record),
        area_cm2=record.neuron.area_cm2,
    )
    assert expected is not None

    result = passive_properties(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.input_resistance_kohm_cm2 == pytest.approx(expected.input_resistance)
    assert result.time_constant_ms == pytest.approx(expected.time_constant)
    assert result.input_resistance_mohm == pytest.approx(expected.input_resistance_mohm)
    assert (result.input_resistance_mohm is None) == (record.neuron.area_cm2 is None)


@pytest.mark.parametrize("neuron", _PRESETS)
def test_membrane_test_matches_the_library(neuron: str) -> None:
    """The tool reports ``run_membrane_test`` of the run's neuron.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_current_clamp(neuron, ACTION_POTENTIAL))
    expected = run_membrane_test(record.neuron)
    assert expected is not None

    result = membrane_test(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.method == "membrane_test"
    assert result.input_resistance_kohm_cm2 == pytest.approx(expected.input_resistance)
    assert result.capacitance_pf == pytest.approx(expected.membrane_capacitance_pf)


def test_fi_curve_rejects_a_voltage_clamp_run() -> None:
    """An I-V run cannot give an F-I curve, and the error says what can."""
    summary = run_voltage_clamp(SQUID_GIANT_AXON, IV_CURVE)
    assert isinstance(summary, RunSummary)

    error = fi_curve(summary.run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert error.suggested_protocol_presets == (FI_CURVE,)


def _iv_of(record: RunRecord) -> IVAnalysisResult:
    """Run the library's I-V analysis on a voltage-clamp run.

    Args:
        record: The run.

    Returns:
        The I-V analysis.
    """
    levels = [float(sweep.stimulus or 0.0) for sweep in record.summary.sweeps]
    return analyze_iv(
        record.results[0]["time"],
        [result["Itotal"] for result in record.results],
        levels,
        *_window(record),
    )


@pytest.mark.parametrize("neuron", _PRESETS)
def test_iv_curve_matches_the_library(neuron: str) -> None:
    """Every point equals that of ``analyze_iv``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_voltage_clamp(neuron, IV_CURVE))
    expected = _iv_of(record)

    result = iv_curve(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert [p.voltage_mv for p in result.points] == expected.voltage_steps
    assert [p.peak_inward_current_ua_per_cm2 for p in result.points] == (
        pytest.approx(expected.peak_inward_currents)
    )
    assert [p.steady_state_current_ua_per_cm2 for p in result.points] == (
        pytest.approx(expected.steady_state_currents)
    )
    assert result.largest_inward_current_ua_per_cm2 == pytest.approx(
        min(expected.peak_inward_currents)
    )
    to_jsonable(result)


@pytest.mark.parametrize("neuron", _PRESETS)
def test_gv_curve_matches_the_library(neuron: str) -> None:
    """The Boltzmann fit equals that of ``compute_gv`` with the Na⁺ reversal.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_voltage_clamp(neuron, NA_CHANNEL_ACTIVATION))
    channel = next(
        ch
        for ch in record.neuron.channels
        if carries_sodium(ch) and ch.gating_variables
    )
    expected = compute_gv(_iv_of(record), channel.reversal_potential(record.neuron))
    assert expected.boltzmann.converged

    result = gv_curve(record.summary.run_id, per_sweep=True)

    assert not isinstance(result, ToolError), result
    assert result.sodium_channel == channel.name
    assert result.v_half_mv == pytest.approx(expected.boltzmann.v_half)
    assert result.slope_factor_mv == pytest.approx(expected.boltzmann.k)
    assert result.point_count == len(expected.points)
    assert not any("not blocked" in note for note in result.notes)
    to_jsonable(result)


def test_gv_curve_of_an_unblocked_run_says_so() -> None:
    """Without the channel block, the note names the channels in the current."""
    record = _run(run_voltage_clamp(SQUID_GIANT_AXON, IV_CURVE))

    result = gv_curve(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert any("not blocked" in note for note in result.notes)


@pytest.mark.parametrize("neuron", _PRESETS)
def test_inactivation_matches_the_library(neuron: str) -> None:
    """The h∞ fit equals that of ``compute_inactivation``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_voltage_clamp(neuron, STEADY_STATE_INACTIVATION))
    expected = compute_inactivation(_iv_of(record))
    assert expected.boltzmann.converged

    result = inactivation(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert result.v_half_mv == pytest.approx(expected.boltzmann.v_half)
    assert result.slope_factor_mv == pytest.approx(expected.boltzmann.k)
    assert result.test_pulse_voltage_mv == 0.0


def test_iv_curve_rejects_a_current_clamp_family() -> None:
    """An F-I run cannot give an I-V curve, and the error says what can."""
    summary = run_current_clamp(SQUID_GIANT_AXON, FI_CURVE)
    assert isinstance(summary, RunSummary)

    error = iv_curve(summary.run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert error.suggested_protocol_presets == (IV_CURVE,)


@pytest.mark.parametrize("neuron", _PRESETS)
def test_impedance_matches_the_library(neuron: str) -> None:
    """Resonance and largest impedance equal those of ``analyze_impedance``.

    Args:
        neuron: Neuron preset name.
    """
    record = _run(run_current_clamp(neuron, FREQUENCY_RESPONSE))
    params = record.summary.spec.protocol_params
    expected = analyze_impedance(
        record.results[0]["time"],
        record.results[0]["voltage"],
        record.stimulus[0],
        *_window(record),
        params["start_frequency"],
        params["end_frequency"],
        area_cm2=record.neuron.area_cm2,
    )
    assert expected is not None

    result = impedance(record.summary.run_id, include_spectrum=True)

    assert not isinstance(result, ToolError), result
    assert result.max_impedance_kohm_cm2 == pytest.approx(expected.max_impedance)
    assert result.max_impedance_mohm == pytest.approx(expected.max_impedance_mohm)
    assert result.resonance_frequency_hz == pytest.approx(expected.resonance_frequency)
    assert result.has_resonance == (expected.resonance_frequency is not None)
    assert result.analyzed_window_ms is None
    assert result.spectrum is not None
    assert len(result.spectrum.frequencies_hz) <= 100
    assert result.spectrum.frequencies_hz[0] == pytest.approx(expected.frequencies[0])
    to_jsonable(result)


def test_impedance_rejects_a_step_run() -> None:
    """A step has no frequency sweep, and the error says what does."""
    summary = run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL)
    assert isinstance(summary, RunSummary)

    error = impedance(summary.run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert error.suggested_protocol_presets == (FREQUENCY_RESPONSE,)


def test_trace_summary_keeps_the_action_potential_peak() -> None:
    """The thinned voltage reaches the simulated peak, and gates are available."""
    record = _run(run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL))
    peak = float(record.results[0]["voltage"].max())

    result = trace_summary(record.summary.run_id, signals=["voltage", "INa", "m"])

    assert not isinstance(result, ToolError), result
    voltage, sodium, gate = result.signals
    assert max(voltage.values) == pytest.approx(peak, rel=1e-4)
    assert sodium.unit == "µA/cm²"
    assert gate.unit == "1"
    assert len(result.time_ms) <= 200
    to_jsonable(result)


def test_fi_curve_of_a_pacemaker_reports_no_rheobase() -> None:
    """A cell that fires without current is not given a rheobase to bracket."""
    record = _run(run_current_clamp(PURKINJE, FI_CURVE))

    result = fi_curve(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert any("no rheobase" in note for note in result.notes)
    assert not any("lower min_stimulus" in note for note in result.notes)


def test_hyperpolarization_of_a_pacemaker_flags_spontaneous_spikes() -> None:
    """Rebound counts of a spontaneously firing cell carry a warning."""
    record = _run(run_current_clamp(PURKINJE, HYPERPOLARIZATION_STEPS))

    result = hyperpolarization(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert any("fires before the step" in note for note in result.notes)


def test_hyperpolarization_of_a_quiet_cell_has_no_spontaneous_warning() -> None:
    """A cell at rest before the step gets no spontaneous-firing note."""
    record = _run(run_current_clamp(THALAMIC_RELAY, HYPERPOLARIZATION_STEPS))

    result = hyperpolarization(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    assert not any("fires before the step" in note for note in result.notes)


def test_inactivation_note_suggests_an_override_it_can_use() -> None:
    """Two-pulse runs cannot use the channel-block preset, so overrides are named."""
    record = _run(run_voltage_clamp(SQUID_GIANT_AXON, STEADY_STATE_INACTIVATION))

    result = inactivation(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    note = next(note for note in result.notes if "not blocked" in note)
    assert "parameter_overrides" in note
    assert "'g_K': 0" in note
    assert "Na+ Channel Activation" not in note


_EVERY_TOOL: list[tuple[Any, str, dict[str, Any]]] = [
    (ap_metrics, "current", {"protocol_preset": REPETITIVE_FIRING}),
    (sfa, "current", {"protocol_preset": REPETITIVE_FIRING}),
    (burst_metrics, "current", {"protocol_preset": REPETITIVE_FIRING}),
    (fi_curve, "current", {"protocol_preset": FI_CURVE}),
    (hyperpolarization, "current", {"protocol_preset": HYPERPOLARIZATION_STEPS}),
    (passive_properties, "current", {"protocol_preset": HYPERPOLARIZATION_STEPS}),
    (membrane_test, "current", {"protocol_preset": ACTION_POTENTIAL}),
    (impedance, "current", {"protocol_preset": FREQUENCY_RESPONSE}),
    (iv_curve, "voltage", {"protocol_preset": IV_CURVE}),
    (gv_curve, "voltage", {"protocol_preset": NA_CHANNEL_ACTIVATION}),
    (inactivation, "voltage", {"protocol_preset": STEADY_STATE_INACTIVATION}),
    (trace_summary, "current", {"protocol_preset": ACTION_POTENTIAL}),
]


@pytest.mark.parametrize("neuron", _PRESETS)
@pytest.mark.parametrize(
    "tool, mode, run", _EVERY_TOOL, ids=[tool.__name__ for tool, _, _ in _EVERY_TOOL]
)
def test_every_tool_result_converts_to_json(
    tool: Callable[..., Any], mode: str, run: dict[str, Any], neuron: str
) -> None:
    """Each tool's result on its own protocol holds only JSON values.

    Args:
        tool: The analysis tool.
        mode: ``"current"`` or ``"voltage"`` clamp.
        run: Arguments of the run tool.
        neuron: Neuron preset name.
    """
    runner = run_current_clamp if mode == "current" else run_voltage_clamp
    record = _run(runner(neuron, **run))

    result = tool(record.summary.run_id)

    assert not isinstance(result, ToolError), result
    to_jsonable(result)
