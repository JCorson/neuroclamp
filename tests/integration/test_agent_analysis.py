"""End-to-end tests of the agent analysis tools against direct library calls."""

from collections.abc import Iterator

import numpy as np
import pytest

from neuroclamp import (
    analyze_aps_from_result,
    analyze_bursts_from_result,
    compute_sfa,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CORTICAL_PYRAMIDAL,
    HYPERPOLARIZATION_STEPS,
    IV_CURVE,
    REPETITIVE_FIRING,
    SQUID_GIANT_AXON,
    THALAMIC_RELAY,
)
from neuroclamp_agent import (
    RunRecord,
    RunSummary,
    ToolError,
    ap_metrics,
    burst_metrics,
    default_registry,
    run_current_clamp,
    run_voltage_clamp,
    sfa,
    to_jsonable,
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
