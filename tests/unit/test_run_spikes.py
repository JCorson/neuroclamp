"""Unit tests for the run-level spike analyses, using hand-built results."""

import dataclasses
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest

from neuroclamp import (
    ClampProtocol,
    ClampRun,
    Neuron,
    SimulationResult,
    analyze_aps,
    analyze_bursts_from_result,
    analyze_run_aps,
    analyze_run_bursts,
    analyze_run_sfa,
    build_current_protocol,
    build_voltage_protocol,
    detect_spontaneous_firing,
)
from neuroclamp.analysis import run_spikes
from neuroclamp.constants import RAMP_PROTOCOL, STEP_PROTOCOL


def _protocol() -> ClampProtocol:
    """Build a three-sweep current-step protocol of 70 ms.

    Returns:
        Sweeps at 0, 5 and 10 µA/cm², with a stimulus from 10 to 60 ms.
    """
    return build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        min_stimulus=0.0,
        max_stimulus=10.0,
        stimulus_step=5.0,
    )


def _run(
    neuron: Neuron,
    spikes: Sequence[Sequence[float]],
    protocol: ClampProtocol | None = None,
) -> ClampRun:
    """Build a run whose sweeps have triangular spikes at chosen times.

    Each spike is a 2 ms triangle from -70 mV up to +30 mV at its peak time.

    Args:
        neuron: The neuron to record in the run.
        spikes: Peak times in ms of the spikes of each sweep.
        protocol: The protocol, with one sweep per entry of ``spikes``;
            defaults to the three-sweep current step.

    Returns:
        The run, with ``"time"`` and ``"voltage"`` results.
    """
    protocol = protocol if protocol is not None else _protocol()
    time = protocol.time_ms
    results = np.zeros(
        (len(spikes), len(time)),
        dtype=[("time", "f8"), ("voltage", "f8"), ("Itotal", "f8")],
    )
    results["time"] = time
    results["voltage"] = -65.0
    for row, peaks in zip(results, spikes):
        for t_peak in peaks:
            mask = np.abs(time - t_peak) < 1.0
            row["voltage"][mask] = -70.0 + (1.0 - np.abs(time[mask] - t_peak)) * 100.0
    return ClampRun(
        neuron=neuron,
        protocol=protocol,
        results=cast("SimulationResult", results),
    )


def test_aps_pool_every_spike_of_every_sweep(hh_model: Neuron) -> None:
    """The means are taken over all spikes of the sweeps, not over sweep means."""
    run = _run(hh_model, [[], [20.0, 30.0], [20.0, 25.0, 30.0, 40.0]])
    result = analyze_run_aps(run)

    per_sweep = [
        analyze_aps(run.results["time"][i], run.results["voltage"][i]) for i in range(3)
    ]
    spikes = [s for ap in per_sweep for s in ap.spikes]
    assert result.sweep_indices == [0, 1, 2]
    assert [ap.spike_count for ap in result.per_sweep] == [0, 2, 4]
    assert result.spike_count == 6
    assert result.mean_threshold_voltage == pytest.approx(
        np.mean([s.threshold_voltage for s in spikes])
    )
    assert result.mean_peak_voltage == pytest.approx(
        np.mean([s.peak_voltage for s in spikes])
    )
    assert result.mean_rise_time == pytest.approx(
        np.mean([s.rise_time for s in spikes])
    )
    assert result.mean_half_width == pytest.approx(
        np.mean([s.half_width for s in spikes])
    )
    assert result.mean_peak_voltage == pytest.approx(30.0, abs=1.0)


def test_aps_ahp_mean_skips_spikes_without_a_trough(hh_model: Neuron) -> None:
    """The AHP mean uses only the spikes that have a measurable trough."""
    last = float(_protocol().time_ms[-1])
    run = _run(hh_model, [[20.0, 30.0, last], [], []])
    result = analyze_run_aps(run, [0])
    spikes = result.per_sweep[0].spikes
    assert result.spike_count == 3
    assert spikes[-1].ahp_depth is None
    measured = [s.ahp_depth for s in spikes[:-1] if s.ahp_depth is not None]
    assert len(measured) == 2
    assert result.mean_ahp_depth == pytest.approx(np.mean(measured))


def test_aps_ahp_mean_is_none_when_no_spike_has_a_trough(hh_model: Neuron) -> None:
    """When every spike peaks on the last sample the AHP mean is None."""
    last = float(_protocol().time_ms[-1])
    result = analyze_run_aps(_run(hh_model, [[last], [], []]))
    assert result.spike_count == 1
    assert result.mean_peak_voltage is not None
    assert result.mean_ahp_depth is None


def test_aps_without_spikes_has_no_means(hh_model: Neuron) -> None:
    """A run with no spikes has a zero count and no means."""
    result = analyze_run_aps(_run(hh_model, [[], [], []]))
    assert result.spike_count == 0
    assert result.mean_threshold_voltage is None
    assert result.mean_peak_voltage is None
    assert result.mean_rise_time is None
    assert result.mean_half_width is None
    assert result.mean_isi is None
    assert result.firing_rate is None


def test_aps_isi_and_rate_only_for_one_sweep(hh_model: Neuron) -> None:
    """The mean ISI and rate come from a single chosen sweep, never a pool."""
    run = _run(hh_model, [[], [20.0, 30.0, 40.0], [20.0, 25.0]])

    one = analyze_run_aps(run, [1])
    assert one.mean_isi == pytest.approx(10.0, abs=0.1)
    assert one.firing_rate == pytest.approx(100.0, rel=0.01)
    assert one.mean_isi == one.per_sweep[0].mean_isi

    several = analyze_run_aps(run, [1, 2])
    assert several.mean_isi is None
    assert several.firing_rate is None
    assert analyze_run_aps(run).mean_isi is None


def test_aps_single_sweep_with_one_spike_has_no_isi(hh_model: Neuron) -> None:
    """A single sweep with one spike has spikes but no interval."""
    result = analyze_run_aps(_run(hh_model, [[], [30.0], []]), [1])
    assert result.spike_count == 1
    assert result.mean_isi is None
    assert result.firing_rate is None


def test_aps_keep_the_order_of_the_sweeps_given(hh_model: Neuron) -> None:
    """The sweeps are reported in the caller's order."""
    run = _run(hh_model, [[], [20.0], [20.0, 30.0]])
    result = analyze_run_aps(run, [2, 0, 1])
    assert result.sweep_indices == [2, 0, 1]
    assert [ap.spike_count for ap in result.per_sweep] == [2, 0, 1]


def test_aps_accept_numpy_integers(hh_model: Neuron) -> None:
    """NumPy integer indices are accepted and reported as plain ints."""
    run = _run(hh_model, [[], [20.0], []])
    result = analyze_run_aps(run, [np.int64(1), np.int64(2)])
    assert result.sweep_indices == [1, 2]
    assert all(type(i) is int for i in result.sweep_indices)


def test_aps_accept_a_numpy_index_array(hh_model: Neuron) -> None:
    """An array of indices, such as from np.flatnonzero, selects those sweeps."""
    run = _run(hh_model, [[], [20.0], [20.0, 30.0]])
    result = analyze_run_aps(run, np.flatnonzero([False, True, True]))
    assert result.sweep_indices == [1, 2]
    assert result.spike_count == 3


@pytest.mark.parametrize("sweeps", [2, np.int64(2)])
def test_aps_reject_a_single_index_for_sweeps(hh_model: Neuron, sweeps: int) -> None:
    """A bare index is a TypeError that shows how to select one sweep.

    Args:
        hh_model: The shared neuron fixture.
        sweeps: One sweep index given in place of a collection.
    """
    run = _run(hh_model, [[], [], []])
    with pytest.raises(TypeError, match=r"pass \[2\]"):
        analyze_run_aps(run, sweeps)  # ty: ignore[invalid-argument-type]


def test_aps_pass_detection_settings_through(hh_model: Neuron) -> None:
    """A minimum spike height above the spikes' peaks finds none."""
    run = _run(hh_model, [[20.0], [20.0], [20.0]])
    assert analyze_run_aps(run).spike_count == 3
    assert analyze_run_aps(run, min_spike_height=50.0).spike_count == 0


@pytest.mark.parametrize("sweeps", [[], [3], [-1], [0, 0], [0, 1, 0]])
def test_aps_reject_bad_sweep_selections(hh_model: Neuron, sweeps: list[int]) -> None:
    """An empty, out-of-range, negative or repeated selection is a ValueError.

    Args:
        hh_model: The shared neuron fixture.
        sweeps: A selection that is not valid for a three-sweep run.
    """
    run = _run(hh_model, [[], [], []])
    with pytest.raises(ValueError, match="sweep"):
        analyze_run_aps(run, sweeps)


@pytest.mark.parametrize("sweep", [True, 1.0, "1", None])
def test_aps_reject_non_integer_sweeps(hh_model: Neuron, sweep: object) -> None:
    """A bool or non-integer sweep index is a TypeError.

    Args:
        hh_model: The shared neuron fixture.
        sweep: A value that is not an integer index.
    """
    run = _run(hh_model, [[], [], []])
    with pytest.raises(TypeError, match="integer"):
        analyze_run_aps(run, [sweep])  # ty: ignore[invalid-argument-type]


def test_aps_error_names_the_run_sweep_count(hh_model: Neuron) -> None:
    """The out-of-range error says how many sweeps the run has."""
    run = _run(hh_model, [[], [], []])
    with pytest.raises(ValueError, match="3 sweep"):
        analyze_run_aps(run, [3])


def _voltage_clamp_run(neuron: Neuron) -> ClampRun:
    """Build a one-sweep voltage-clamp run with a flat voltage trace.

    Args:
        neuron: The neuron to record in the run.

    Returns:
        The run.
    """
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
    )
    return _run(neuron, [[]], protocol)


def test_aps_reject_a_voltage_clamp_run(hh_model: Neuron) -> None:
    """A voltage-clamp run is rejected with a ValueError naming the mode."""
    with pytest.raises(ValueError, match="current-clamp run, not a Voltage Clamp"):
        analyze_run_aps(_voltage_clamp_run(hh_model))


def test_sfa_defaults_to_the_sweep_with_the_most_spikes(hh_model: Neuron) -> None:
    """With no sweep given, the most-spiking sweep is analyzed."""
    run = _run(hh_model, [[], [20.0, 30.0, 40.0], [20.0, 30.0]])
    result = analyze_run_sfa(run)
    assert result.sweep_index == 1
    assert result.spike_count == 3
    assert result.curve is not None
    assert result.curve.label == ""
    assert len(result.curve.instantaneous_frequencies) == 2


def test_sfa_tie_goes_to_the_last_sweep(hh_model: Neuron) -> None:
    """Sweeps tied on spike count resolve to the last of them."""
    run = _run(hh_model, [[20.0, 30.0], [20.0, 30.0], []])
    assert analyze_run_sfa(run).sweep_index == 1


def test_sfa_without_spikes_uses_the_last_sweep(hh_model: Neuron) -> None:
    """When no sweep fires the last sweep is analyzed and has no curve."""
    result = analyze_run_sfa(_run(hh_model, [[], [], []]))
    assert result.sweep_index == 2
    assert result.spike_count == 0
    assert result.curve is None


def test_sfa_curve_is_none_below_two_spikes(hh_model: Neuron) -> None:
    """A sweep with a single spike has a spike count but no curve."""
    result = analyze_run_sfa(_run(hh_model, [[], [30.0], []]))
    assert result.sweep_index == 1
    assert result.spike_count == 1
    assert result.curve is None


def test_sfa_explicit_sweep_is_analyzed_even_if_not_most_spiking(
    hh_model: Neuron,
) -> None:
    """A given sweep is analyzed whatever the other sweeps contain."""
    run = _run(hh_model, [[20.0, 30.0], [20.0, 30.0, 40.0, 50.0], []])
    result = analyze_run_sfa(run, 0)
    assert result.sweep_index == 0
    assert result.spike_count == 2
    assert result.curve is not None
    assert result.curve.instantaneous_frequencies == pytest.approx([100.0], rel=0.01)


@pytest.mark.parametrize("sweep", [-1, 3])
def test_sfa_rejects_a_sweep_outside_the_run(hh_model: Neuron, sweep: int) -> None:
    """A sweep index outside the run is a ValueError.

    Args:
        hh_model: The shared neuron fixture.
        sweep: An index that is not valid for a three-sweep run.
    """
    with pytest.raises(ValueError, match="3 sweep"):
        analyze_run_sfa(_run(hh_model, [[], [], []]), sweep)


def test_sfa_rejects_a_bool_sweep(hh_model: Neuron) -> None:
    """A bool is not accepted as a sweep index."""
    with pytest.raises(TypeError, match="integer"):
        analyze_run_sfa(_run(hh_model, [[], [], []]), True)


def test_sfa_rejects_a_voltage_clamp_run(hh_model: Neuron) -> None:
    """A voltage-clamp run is rejected with a ValueError."""
    with pytest.raises(ValueError, match="current-clamp run"):
        analyze_run_sfa(_voltage_clamp_run(hh_model))


def test_bursts_match_the_single_sweep_analysis(hh_model: Neuron) -> None:
    """A sweep's burst analysis equals analyzing that sweep's result directly."""
    run = _run(hh_model, [[], [20.0, 23.0, 26.0, 29.0, 55.0], [20.0, 40.0]])
    result = analyze_run_bursts(run, 1, isi_threshold_ms=8.0)
    expected = analyze_bursts_from_result(run.results[1], isi_threshold_ms=8.0)
    assert result.sweep_index == 1
    assert result.spike_count == 5
    assert result.analysis == expected
    assert result.analysis.burst_count == 1
    assert result.analysis.bursts[0].spike_count == 4
    assert result.analysis.unburst_spike_count == 1


def test_bursts_default_to_the_sweep_with_the_most_spikes(hh_model: Neuron) -> None:
    """With no sweep given, the most-spiking sweep is analyzed; a tie is the last."""
    run = _run(hh_model, [[20.0, 23.0], [20.0, 23.0, 26.0], [20.0, 23.0, 26.0]])
    assert analyze_run_bursts(run).sweep_index == 2


def test_bursts_pass_the_minimum_spikes_per_burst(hh_model: Neuron) -> None:
    """A group smaller than min_spikes_per_burst is not a burst."""
    run = _run(hh_model, [[], [20.0, 23.0], []])
    assert analyze_run_bursts(run, 1, isi_threshold_ms=8.0).analysis.burst_count == 1
    result = analyze_run_bursts(run, 1, isi_threshold_ms=8.0, min_spikes_per_burst=3)
    assert result.analysis.burst_count == 0


@pytest.mark.parametrize("spikes", [[], [30.0]])
def test_bursts_with_fewer_than_two_spikes_find_none(
    hh_model: Neuron, spikes: list[float]
) -> None:
    """Zero or one spike gives a burst count of zero rather than an error.

    Args:
        hh_model: The shared neuron fixture.
        spikes: Spike peak times of the only spiking sweep.
    """
    result = analyze_run_bursts(_run(hh_model, [[], spikes, []]))
    assert result.analysis.burst_count == 0
    assert result.spike_count == len(spikes)


def test_bursts_reject_a_voltage_clamp_run(hh_model: Neuron) -> None:
    """A voltage-clamp run is rejected with a ValueError."""
    with pytest.raises(ValueError, match="current-clamp run"):
        analyze_run_bursts(_voltage_clamp_run(hh_model))


def test_bursts_reject_a_sweep_outside_the_run(hh_model: Neuron) -> None:
    """A sweep index outside the run is a ValueError."""
    with pytest.raises(ValueError, match="3 sweep"):
        analyze_run_bursts(_run(hh_model, [[], [], []]), 5)


def test_spontaneous_firing_counts_only_spikes_before_the_stimulus(
    hh_model: Neuron,
) -> None:
    """Spikes before the stimulus window count; spikes during it do not."""
    run = _run(hh_model, [[5.0, 30.0], [30.0, 40.0], [3.0, 7.0]])
    result = detect_spontaneous_firing(run)
    assert result.fires_spontaneously
    assert result.stimulus_start == pytest.approx(10.0)
    assert result.sweep_indices == [0, 1, 2]
    assert result.spike_counts == [1, 0, 2]


def test_spontaneous_firing_is_false_when_only_the_stimulus_evokes_spikes(
    hh_model: Neuron,
) -> None:
    """A run that fires only during the stimulus is not spontaneous."""
    result = detect_spontaneous_firing(_run(hh_model, [[], [30.0], [20.0, 30.0]]))
    assert not result.fires_spontaneously
    assert result.spike_counts == [0, 0, 0]


def test_spontaneous_firing_spike_onset_decides_not_the_peak(
    hh_model: Neuron,
) -> None:
    """A spike whose onset is before the start counts even if it peaks after it."""
    run = _run(hh_model, [[10.5], [12.5], []])
    result = detect_spontaneous_firing(run)
    assert result.spike_counts == [1, 0, 0]


def test_spontaneous_firing_start_is_exclusive(
    hh_model: Neuron, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spike whose threshold time equals the stimulus start is not counted.

    Detection interpolates the threshold time between samples, so no synthetic
    trace puts it exactly on the stimulus start; the spike analysis is replaced
    with one whose threshold time is set to the start and to just before it.
    """
    run = _run(hh_model, [[], [30.0], []])
    start = run.protocol.stimulus_window_ms[0]
    ap = analyze_run_aps(run, [1]).per_sweep[0]
    spike = dataclasses.replace(ap.spikes[0], upstroke_start_time=start)
    ap_at_start = dataclasses.replace(ap, spikes=[spike])
    monkeypatch.setattr(
        run_spikes, "_analyze_sweeps", lambda *args, **kwargs: [ap_at_start]
    )
    assert detect_spontaneous_firing(run, [1]).spike_counts == [0]
    before = dataclasses.replace(spike, upstroke_start_time=start - 0.025)
    ap_before = dataclasses.replace(ap, spikes=[before])
    monkeypatch.setattr(
        run_spikes, "_analyze_sweeps", lambda *args, **kwargs: [ap_before]
    )
    assert detect_spontaneous_firing(run, [1]).spike_counts == [1]


def test_spontaneous_firing_honors_the_sweep_selection(hh_model: Neuron) -> None:
    """Only the chosen sweeps are checked, in the order given."""
    run = _run(hh_model, [[5.0], [], [5.0, 7.0]])
    result = detect_spontaneous_firing(run, [2, 1])
    assert result.sweep_indices == [2, 1]
    assert result.spike_counts == [2, 0]


def test_spontaneous_firing_needs_a_pre_stimulus_period(hh_model: Neuron) -> None:
    """A protocol whose stimulus starts at time zero is rejected."""
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=0.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        min_stimulus=0.0,
        max_stimulus=10.0,
        stimulus_step=5.0,
    )
    run = _run(hh_model, [[], [], []], protocol)
    with pytest.raises(ValueError, match="pre-stimulus period"):
        detect_spontaneous_firing(run)


def test_spontaneous_firing_rejects_current_before_the_stimulus(
    hh_model: Neuron,
) -> None:
    """A ramp that holds a nonzero current before the stimulus is rejected."""
    protocol = build_current_protocol(
        RAMP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        start_current=5.0,
        end_current=20.0,
    )
    run = _run(hh_model, [[]], protocol)
    with pytest.raises(ValueError, match="injects current before the stimulus"):
        detect_spontaneous_firing(run)


def test_spontaneous_firing_accepts_a_ramp_from_zero(hh_model: Neuron) -> None:
    """A ramp that starts at zero current has nothing injected before it."""
    protocol = build_current_protocol(
        RAMP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        start_current=0.0,
        end_current=20.0,
    )
    run = _run(hh_model, [[5.0]], protocol)
    assert detect_spontaneous_firing(run).spike_counts == [1]


def test_spontaneous_firing_rejects_a_voltage_clamp_run(hh_model: Neuron) -> None:
    """A voltage-clamp run is rejected with a ValueError."""
    with pytest.raises(ValueError, match="current-clamp run"):
        detect_spontaneous_firing(_voltage_clamp_run(hh_model))


@pytest.mark.parametrize("sweeps", [[], [3], [1, 1]])
def test_spontaneous_firing_rejects_bad_sweep_selections(
    hh_model: Neuron, sweeps: list[int]
) -> None:
    """An empty, out-of-range or repeated selection is a ValueError.

    Args:
        hh_model: The shared neuron fixture.
        sweeps: A selection that is not valid for a three-sweep run.
    """
    with pytest.raises(ValueError, match="sweep"):
        detect_spontaneous_firing(_run(hh_model, [[], [], []]), sweeps)
