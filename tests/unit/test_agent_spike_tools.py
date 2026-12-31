"""Tests for the agent's spike-analysis tools and trace summary (no simulation)."""

from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest

from neuroclamp import Neuron, build_current_protocol
from neuroclamp.constants import CURRENT_CLAMP, STEP_PROTOCOL
from neuroclamp_agent import ToolError, default_registry, to_jsonable
from neuroclamp_agent._limits import MAX_SPIKES_PER_SWEEP, MAX_TRACE_POINTS
from neuroclamp_agent.registry import RunRecord
from neuroclamp_agent.results import AnalysisReport, RunSpec, RunSummary, TraceSummary
from neuroclamp_agent.tools import ap_metrics, burst_metrics, sfa, trace_summary
from tests._runs import run_with_spikes

_RUN_ID = "spiky"
_SPIKES = 25


@pytest.fixture(autouse=True)
def _stored_run() -> Iterator[None]:
    """Store a two-sweep current-clamp run with spikes in sweep 1 only.

    Yields:
        Nothing.
    """
    registry = default_registry()
    registry.clear()
    spec = RunSpec(
        clamp_mode=CURRENT_CLAMP,
        neuron_preset="preset",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type=STEP_PROTOCOL,
        protocol_params={},
        blocked_channels=(),
        noise_seed=None,
        sampling_frequency=10_000.0,
        initial_voltage=-65.0,
        initial_ca_i=None,
        neuroclamp_version="0",
    )
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        sampling_frequency=10_000.0,
        pre_stimulus_duration=10.0,
        stimulus_duration=500.0,
        post_stimulus_duration=10.0,
        min_stimulus=5.0,
        max_stimulus=10.0,
        stimulus_step=5.0,
    )
    peaks = [[30.0 + 20.0 * i for i in range(_SPIKES)]]
    run = run_with_spikes(Neuron(), protocol, spikes=[[], *peaks])
    summary = RunSummary(_RUN_ID, 2, 520.0, (), spec, ("a note",))
    registry.add(RunRecord(run, summary))
    yield
    registry.clear()


def _report(result: Any) -> AnalysisReport[Any]:
    """Narrow a tool result to a report.

    Args:
        result: A tool's result.

    Returns:
        The report.
    """
    assert isinstance(result, AnalysisReport), result
    return result


def test_ap_metrics_default_leaves_out_the_spike_lists() -> None:
    """The summary keeps the pooled counts and means and notes the omission."""
    report = _report(ap_metrics(_RUN_ID))

    assert report.result.per_sweep == []
    assert report.result.spike_count == _SPIKES
    assert report.result.mean_peak_voltage == pytest.approx(30.0)
    assert report.notes[0] == "a note"
    assert "per_sweep" in report.notes[1]


def test_ap_metrics_per_sweep_caps_each_list_and_names_the_cut() -> None:
    """Per-sweep detail holds the first spikes of each sweep, with a note."""
    report = _report(ap_metrics(_RUN_ID, per_sweep=True))

    sweep = report.result.per_sweep[1]
    assert len(sweep.spikes) == MAX_SPIKES_PER_SWEEP
    assert len(sweep.isis) == MAX_SPIKES_PER_SWEEP - 1
    assert sweep.spike_count == _SPIKES
    assert report.result.spike_count == _SPIKES
    assert any(f"first {MAX_SPIKES_PER_SWEEP} of {_SPIKES}" in n for n in report.notes)
    assert report.result.per_sweep[0].spikes == []


def test_ap_metrics_selects_sweeps() -> None:
    """Only the chosen sweeps count."""
    report = _report(ap_metrics(_RUN_ID, sweeps=[0]))

    assert report.result.sweep_indices == [0]
    assert report.result.spike_count == 0


@pytest.mark.parametrize("sweeps", ["01", [], [True], [1.5], [None], 3])
def test_ap_metrics_rejects_malformed_sweeps(sweeps: object) -> None:
    """A sweeps argument that is not a non-empty list of integers is invalid.

    Args:
        sweeps: A malformed argument.
    """
    result = ap_metrics(_RUN_ID, sweeps=cast(Any, sweeps))

    assert isinstance(result, ToolError)
    assert result.error == "invalid_argument"


def test_ap_metrics_rejects_a_sweep_outside_the_run() -> None:
    """A sweep index beyond the run is out of range."""
    result = ap_metrics(_RUN_ID, sweeps=[0, 2])

    assert isinstance(result, ToolError)
    assert result.error == "out_of_range"
    assert "0 to 1" in result.message


@pytest.mark.parametrize("tool", [ap_metrics, sfa, burst_metrics])
def test_spike_tools_reject_a_per_sweep_flag_that_is_not_a_bool(
    tool: Callable[..., Any],
) -> None:
    """``per_sweep`` must be a bool.

    Args:
        tool: A spike tool.
    """
    result = tool(_RUN_ID, per_sweep=cast(Any, "yes"))

    assert isinstance(result, ToolError)
    assert result.error == "invalid_argument"


@pytest.mark.parametrize("tool", [sfa, burst_metrics])
def test_single_sweep_spike_tools_check_the_sweep(tool: Callable[..., Any]) -> None:
    """A sweep index of the wrong type or outside the run is an error.

    Args:
        tool: A single-sweep spike tool.
    """
    assert tool(_RUN_ID, cast(Any, "1")).error == "invalid_argument"
    assert tool(_RUN_ID, 5).error == "out_of_range"
    assert tool("missing").error == "unknown_run"


def test_sfa_default_leaves_out_the_frequencies_and_per_sweep_cuts_them() -> None:
    """The adaptation index is kept; the frequency lists are opt-in and capped."""
    default = _report(sfa(_RUN_ID))
    detail = _report(sfa(_RUN_ID, per_sweep=True))

    assert default.result.sweep_index == 1
    assert default.result.curve is not None
    assert default.result.curve.instantaneous_frequencies == []
    assert any("per_sweep" in note for note in default.notes)
    assert detail.result.curve is not None
    assert len(detail.result.curve.instantaneous_frequencies) == MAX_SPIKES_PER_SWEEP
    assert len(detail.result.curve.spike_indices) == MAX_SPIKES_PER_SWEEP
    assert detail.result.curve.adaptation_index == pytest.approx(
        default.result.curve.adaptation_index
    )
    assert any("cut" in note for note in detail.notes)


def test_burst_metrics_default_leaves_out_the_bursts() -> None:
    """Burst counts and means stay; the burst list is opt-in."""
    default = _report(burst_metrics(_RUN_ID))
    detail = _report(burst_metrics(_RUN_ID, per_sweep=True))

    assert default.result.analysis.bursts == []
    assert default.result.spike_count == _SPIKES
    assert len(detail.result.analysis.bursts) <= MAX_SPIKES_PER_SWEEP
    assert detail.result.analysis.burst_count == default.result.analysis.burst_count


def test_trace_summary_caps_points_and_keeps_the_peak() -> None:
    """A long window is thinned to the point cap without losing a spike peak."""
    summary = trace_summary(_RUN_ID, sweep=1, max_points=40)

    assert isinstance(summary, TraceSummary)
    assert summary.method == "min-max per bucket"
    assert len(summary.time) <= 40
    voltage = summary.signals[0]
    assert voltage.name == "voltage"
    assert voltage.unit == "mV"
    assert max(voltage.values) == pytest.approx(30.0)
    assert voltage.window_max == pytest.approx(30.0)
    assert summary.signals[1].name == "stimulus"
    assert summary.signals[1].unit == "µA/cm²"
    assert summary.source_sample_count == 5201
    assert summary.source_sample_interval == pytest.approx(0.1)


def test_trace_summary_returns_every_sample_of_a_short_window() -> None:
    """A window within the point cap is returned unthinned."""
    summary = trace_summary(_RUN_ID, start_ms=10.0, end_ms=11.0)

    assert isinstance(summary, TraceSummary)
    assert summary.method == "all samples"
    assert len(summary.time) == summary.source_sample_count == 11
    assert summary.start == pytest.approx(10.0)
    assert summary.end == pytest.approx(11.0)
    converted = to_jsonable(summary)
    assert converted["units"]["time"] == "ms"
    assert converted["signals"][0]["unit"] == "mV"
    assert "units" not in converted["signals"][0]


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"sweep": 2}, "out_of_range"),
        ({"sweep": True}, "invalid_argument"),
        ({"sweep": None}, "invalid_argument"),
        ({"max_points": 1}, "out_of_range"),
        ({"max_points": MAX_TRACE_POINTS + 1}, "out_of_range"),
        ({"max_points": 2.5}, "invalid_argument"),
        ({"start_ms": "0"}, "invalid_argument"),
        ({"end_ms": float("nan")}, "invalid_argument"),
        ({"start_ms": 900.0}, "out_of_range"),
        ({"start_ms": 5.0, "end_ms": 5.0}, "out_of_range"),
        ({"start_ms": 5.0001, "end_ms": 5.0002}, "out_of_range"),
        ({"signals": []}, "invalid_argument"),
        ({"signals": "voltage"}, "invalid_argument"),
        ({"signals": ["a", "b", "c", "d", "e"]}, "invalid_argument"),
    ],
)
def test_trace_summary_rejects_bad_arguments(kwargs: dict[str, Any], code: str) -> None:
    """Each malformed argument gives a specific error.

    Args:
        kwargs: Arguments passed to the tool.
        code: Expected error code.
    """
    result = trace_summary(_RUN_ID, **cast(Any, kwargs))

    assert isinstance(result, ToolError)
    assert result.error == code


def test_trace_summary_lists_the_run_signals_for_an_unknown_one() -> None:
    """An unknown signal gives the run's signals as the valid values."""
    result = trace_summary(_RUN_ID, signals=["voltage", "bogus"])

    assert isinstance(result, ToolError)
    assert "voltage" in result.valid_values
    assert "stimulus" in result.valid_values
    assert "bogus" not in result.valid_values


def test_trace_summary_of_an_unknown_run() -> None:
    """An unknown run is reported with the stored IDs."""
    result = trace_summary("missing")

    assert isinstance(result, ToolError)
    assert result.valid_values == (_RUN_ID,)


@pytest.mark.parametrize("tenths", range(101, 131))
def test_trace_window_includes_the_samples_at_its_bounds(tenths: int) -> None:
    """A window keeps the samples at both bounds despite floating-point error.

    Args:
        tenths: End of the window in units of the 0.1 ms sample interval.
    """
    end = tenths / 10
    summary = trace_summary(_RUN_ID, start_ms=end - 0.1, end_ms=end)

    assert isinstance(summary, TraceSummary)
    assert summary.source_sample_count == 2
    assert summary.end == pytest.approx(end)
