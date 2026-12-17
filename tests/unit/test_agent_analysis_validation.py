"""Tests of the agent analysis tools on synthetic runs (no simulation runs)."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from neuroclamp import analyze_aps_from_result
from neuroclamp.constants import VOLTAGE_CLAMP
from neuroclamp_agent import (
    ToolError,
    ap_metrics,
    burst_metrics,
    default_registry,
    sfa,
    to_jsonable,
)
from tests._agent_runs import DT_MS, store_run

#: Samples in a synthetic 130 ms sweep.
_SAMPLES = int(130 / DT_MS)

_SPIKING_TOOLS: list[Callable[..., Any]] = [ap_metrics, sfa, burst_metrics]


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Give each test an empty run registry.

    Yields:
        Nothing.
    """
    default_registry().clear()
    yield
    default_registry().clear()


def _spike_train(peak_times_ms: list[float]) -> np.ndarray:
    """Build a voltage trace at -65 mV with a 1 ms spike at each given time.

    Args:
        peak_times_ms: Times of the spike peaks in ms.

    Returns:
        The voltage in mV.
    """
    time = np.arange(_SAMPLES) * DT_MS
    voltage = np.full(_SAMPLES, -65.0)
    for peak in peak_times_ms:
        rising = (time >= peak - 0.5) & (time < peak)
        voltage[rising] = -65.0 + 95.0 * (time[rising] - (peak - 0.5)) / 0.5
        falling = (time >= peak) & (time < peak + 0.5)
        voltage[falling] = 30.0 - 105.0 * (time[falling] - peak) / 0.5
        trough = (time >= peak + 0.5) & (time < peak + 3.0)
        voltage[trough] = -70.0 + 2.0 * (time[trough] - (peak + 0.5))
    return voltage


#: Spike peaks whose intervals lengthen from 5 to 25 ms.
_ADAPTING = [20.0, 25.0, 35.0, 50.0, 70.0, 95.0]


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_reject_a_voltage_clamp_run(tool: Callable[..., Any]) -> None:
    """A voltage-clamp run is incompatible and the error names a preset to run.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([np.zeros(_SAMPLES)], clamp_mode=VOLTAGE_CLAMP)

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert "run_current_clamp" in error.message
    assert error.suggested_protocol_presets


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_report_a_silent_run(tool: Callable[..., Any]) -> None:
    """A run without spikes gives ``no_spikes``, not empty measurements.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([np.full(_SAMPLES, -65.0)])

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "no_spikes"
    assert error.suggested_protocol_presets


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_report_an_unknown_run(tool: Callable[..., Any]) -> None:
    """A run ID that names no stored run gives ``unknown_run``.

    Args:
        tool: The analysis tool.
    """
    error = tool("missing")

    assert isinstance(error, ToolError)
    assert error.error == "unknown_run"


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_reject_a_sweep_outside_the_run(
    tool: Callable[..., Any],
) -> None:
    """A sweep index past the last sweep is out of range.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])

    error = tool(run_id, sweep=1)

    assert isinstance(error, ToolError)
    assert error.error == "out_of_range"


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_reject_a_non_boolean_option(tool: Callable[..., Any]) -> None:
    """``per_sweep`` must be true or false.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])

    error = tool(run_id, per_sweep="yes")

    assert isinstance(error, ToolError)
    assert error.error == "invalid_argument"


def test_ap_metrics_of_one_sweep_match_the_library() -> None:
    """One sweep's measurements are those of ``analyze_aps_from_result``."""
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])
    record = default_registry().get(run_id)
    assert record is not None
    expected = analyze_aps_from_result(record.results[0])

    result = ap_metrics(run_id, per_sweep=True)

    assert not isinstance(result, ToolError)
    assert result.spike_count == expected.spike_count == 6
    assert result.mean_peak_mv == pytest.approx(expected.mean_peak_voltage)
    assert result.mean_half_width_ms == pytest.approx(expected.mean_half_width)
    assert result.firing_rate_hz == pytest.approx(expected.firing_rate)
    assert result.per_sweep is not None
    assert result.per_sweep[0].spike_count == 6
    to_jsonable(result)


def test_ap_metrics_pool_sweeps_without_a_firing_rate() -> None:
    """Spikes of several sweeps are pooled, and no single rate is reported."""
    run_id = store_run(
        [_spike_train([20.0]), _spike_train([20.0, 40.0])], spike_counts=[1, 2]
    )

    result = ap_metrics(run_id)

    assert not isinstance(result, ToolError)
    assert result.spike_count == 3
    assert result.sweep_indices == (0, 1)
    assert result.firing_rate_hz is None
    assert result.per_sweep is None


def test_sfa_measures_slowing_on_the_most_spiking_sweep() -> None:
    """Lengthening intervals give a positive adaptation index."""
    run_id = store_run(
        [_spike_train([20.0]), _spike_train(_ADAPTING)], spike_counts=[1, 6]
    )

    result = sfa(run_id, include_frequencies=True)

    assert not isinstance(result, ToolError)
    assert result.selected.sweep_index == 1
    assert result.selected.first_instantaneous_frequency_hz == pytest.approx(200.0)
    assert result.selected.last_instantaneous_frequency_hz == pytest.approx(40.0)
    assert result.selected.adaptation_index == pytest.approx(0.8)
    assert result.instantaneous_frequencies_hz is not None
    assert len(result.instantaneous_frequencies_hz) == 5
    to_jsonable(result)


def test_sfa_reports_a_chosen_sweep_with_one_spike() -> None:
    """A chosen sweep with a single spike has no interval to measure."""
    run_id = store_run(
        [_spike_train([20.0]), _spike_train(_ADAPTING)], spike_counts=[1, 6]
    )

    error = sfa(run_id, sweep=0)

    assert isinstance(error, ToolError)
    assert error.error == "no_spikes"


def test_burst_metrics_find_two_bursts() -> None:
    """Two tight clusters separated by a long gap are two bursts."""
    peaks = [20.0, 24.0, 28.0, 80.0, 84.0, 88.0]
    run_id = store_run([_spike_train(peaks)], spike_counts=[6])

    result = burst_metrics(run_id, isi_threshold_ms=10.0, per_sweep=True)

    assert not isinstance(result, ToolError)
    assert result.selected.burst_count == 2
    assert result.selected.mean_spikes_per_burst == pytest.approx(3.0)
    assert result.selected.burst_start_times_ms == pytest.approx((20.0, 80.0))
    assert result.selected.threshold_method == "user"
    assert result.per_sweep == (result.selected,)
    to_jsonable(result)


@pytest.mark.parametrize("threshold", [0.0, -1.0, True, "5", float("nan")])
def test_burst_metrics_reject_an_invalid_threshold(threshold: Any) -> None:
    """The interval threshold must be a positive number.

    Args:
        threshold: The threshold given.
    """
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])

    error = burst_metrics(run_id, isi_threshold_ms=threshold)

    assert isinstance(error, ToolError)
    assert error.error == "invalid_argument"
