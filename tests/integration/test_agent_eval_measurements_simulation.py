"""Tests that check the agent eval measurements against the library's analyses."""

import pytest

from neuroclamp import (
    ClampRun,
    analyze_hyperpolarization,
    analyze_iv,
    analyze_run_aps,
    analyze_run_sfa,
    build_voltage_protocol,
    compute_fi_point,
    run_membrane_test,
    simulate_voltage_clamp,
)
from tests.agent_evals import _ground_truth as gt

_SQUID = "Squid Giant Axon (Classic HH)"
_FAST_SPIKING = "Fast-Spiking Interneuron"
_PYRAMIDAL = "Cortical Pyramidal Neuron"
_PURKINJE = "Purkinje Neuron"
_RELAY = "Thalamic Relay Neuron"
_CA1 = "Hippocampal CA1 Pyramidal Neuron"
_SUBTHALAMIC = "Subthalamic Nucleus Neuron"


def test_passive_resistance_matches_the_membrane_test() -> None:
    """The leak sets the resistance that a passive test pulse measures."""
    neuron = gt.preset_neuron(_PYRAMIDAL)
    measured = run_membrane_test(neuron).input_resistance
    assert gt.passive_resistance(neuron) == pytest.approx(measured, rel=0.01)


def test_rheobase_separates_silent_from_firing_steps() -> None:
    """The neuron fires at the rheobase and not slightly below it."""
    neuron = gt.preset_neuron(_SQUID)
    rheobase = gt.rheobase(neuron, 20.0)
    for current, fires in ((rheobase, True), (rheobase - 0.02, False)):
        aps = analyze_run_aps(gt.run_step(neuron, current))
        assert (aps.per_sweep[0].spike_count > 0) is fires


def test_rheobase_needs_a_sufficient_current() -> None:
    """A bracket that does not contain the rheobase is an error."""
    with pytest.raises(ValueError, match="no rheobase"):
        gt.rheobase(gt.preset_neuron(_SQUID), 1.0)


def test_spike_times_match_the_detected_spikes() -> None:
    """Zero crossings find every spike, also at a very high rate."""
    run = gt.run_step(gt.preset_neuron(_FAST_SPIKING), 100.0)
    assert len(gt.spike_times(run)) == analyze_run_aps(run).per_sweep[0].spike_count


def test_spontaneous_rate_matches_the_mean_interval() -> None:
    """The settled rate of a pacemaker agrees with the detected spikes."""
    neuron = gt.preset_neuron(_SUBTHALAMIC)
    run = gt.run_step(neuron, 0.0, duration=5000.0, post=0.0)
    mean_isi = analyze_run_aps(run).per_sweep[0].mean_isi
    assert mean_isi is not None
    assert gt.spontaneous_rate(neuron) == pytest.approx(1000.0 / mean_isi, rel=0.05)
    assert gt.spontaneous_rate(gt.preset_neuron(_SQUID)) == 0.0


@pytest.mark.parametrize(
    ("name", "current"), [(_FAST_SPIKING, 100.0), (_PYRAMIDAL, 15.0)]
)
def test_fires_until_end_matches_the_fi_point(name: str, current: float) -> None:
    """Sustained firing and depolarization block are told apart."""
    neuron = gt.preset_neuron(name)
    aps = analyze_run_aps(gt.run_step(neuron, current)).per_sweep[0]
    point = compute_fi_point(aps, current, 50.0, 550.0)
    assert gt.fires_until_end(neuron, current) is point.fires_throughout


@pytest.mark.parametrize(
    ("name", "current", "holding"),
    [(_RELAY, -4.0, 0.0), (_FAST_SPIKING, -10.0, 0.0), (_PURKINJE, -1.0, -3.0)],
)
def test_sag_and_rebound_match_the_analysis(
    name: str, current: float, holding: float
) -> None:
    """The direct voltage reading agrees with the library's sag ratio."""
    neuron = gt.preset_neuron(name)
    run = gt.run_current(
        neuron,
        holding=holding,
        min_stimulus=current,
        max_stimulus=current / 2,
        stimulus_step=-current / 2,
        pre_stimulus_duration=50.0,
        stimulus_duration=500.0,
        post_stimulus_duration=100.0,
    )
    point = analyze_hyperpolarization(run, rebound_window_ms=100.0).points[0]
    sag = gt.sag_ratio(neuron, current, holding)
    assert sag == pytest.approx(point.sag_ratio, abs=0.01)
    if not holding:
        assert gt.rebound_spikes(neuron, current) == point.rebound_spike_count


def test_sag_ratio_rejects_a_firing_neuron() -> None:
    """Spikes would distort the baseline and the steady state."""
    with pytest.raises(ValueError, match="spikes"):
        gt.sag_ratio(gt.preset_neuron(_PURKINJE), -1.0)


def test_adaptation_index_matches_the_analysis() -> None:
    """The index from zero crossings agrees with the library's."""
    neuron = gt.preset_neuron(_CA1)
    curve = analyze_run_sfa(gt.run_step(neuron, 12.0)).curve
    assert curve is not None
    index = gt.adaptation_index(neuron, 12.0)
    assert index == pytest.approx(curve.adaptation_index, abs=0.01)


def test_peak_inward_voltage_matches_the_iv_curve() -> None:
    """The voltage of the largest inward current agrees with the I-V analysis."""
    neuron = gt.preset_neuron(_CA1)
    protocol = build_voltage_protocol(
        "Step",
        holding_voltage=-70.0,
        min_stimulus=-40.0,
        max_stimulus=20.0,
        stimulus_step=2.0,
        pre_stimulus_duration=5.0,
        stimulus_duration=20.0,
        post_stimulus_duration=5.0,
    )
    results = simulate_voltage_clamp(neuron, protocol.stimulus)
    run = ClampRun(neuron=neuron, protocol=protocol, results=results)
    largest = min(analyze_iv(run).points, key=lambda p: p.peak_inward_current or 0.0)
    measured = gt.peak_inward_voltage(neuron, -70.0)
    assert measured == pytest.approx(largest.voltage_step, abs=2.0)


def test_steady_resistance_is_below_the_passive_resistance() -> None:
    """Channels open at rest add conductance to the leak."""
    neuron = gt.preset_neuron(_CA1)
    assert 0 < gt.steady_resistance(neuron, -0.5) < gt.passive_resistance(neuron)


def test_follows_pulses_depends_on_frequency() -> None:
    """The squid axon follows slow pulses and skips fast ones."""
    neuron = gt.preset_neuron(_SQUID)
    assert gt.follows_pulses(neuron, 60.0, 1.0, 50.0)
    assert not gt.follows_pulses(neuron, 60.0, 1.0, 400.0)


def test_library_measurements_are_physiological() -> None:
    """Measurements that use a library analysis run and give plausible values."""
    assert 0.1 < gt.half_width(gt.preset_neuron(_FAST_SPIKING), 30.0) < 1.0
    assert gt.fi_slope(gt.preset_neuron(_CA1), 10.0, 30.0, 5.0) > 0
    assert 2.0 < gt.resonance_frequency(gt.preset_neuron(_CA1), 0.25) < 20.0
    assert -90.0 < gt.inactivation_midpoint(_PYRAMIDAL) < -30.0
    assert gt.narrowest_spike() in gt.NEURON_PRESETS


def test_measurements_that_find_nothing_raise() -> None:
    """A missing result is an error rather than a misleading value."""
    squid = gt.preset_neuron(_SQUID)
    with pytest.raises(ValueError, match="no half-width"):
        gt.half_width(squid, 0.0)
    with pytest.raises(ValueError, match="too few steps"):
        gt.fi_slope(squid, 0.0, 1.0, 0.5)
