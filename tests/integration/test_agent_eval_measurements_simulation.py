"""Tests that check the agent eval measurements against the library's analyses."""

from collections.abc import Callable

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    analyze_hyperpolarization,
    analyze_impedance,
    analyze_iv,
    analyze_run_aps,
    analyze_run_sfa,
    build_voltage_protocol,
    compute_fi_point,
    run_membrane_test,
    simulate_voltage_clamp,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CHIRP_PROTOCOL,
    CORTICAL_PYRAMIDAL,
    FAST_SPIKING_INTERNEURON,
    PURKINJE,
    SQUID_GIANT_AXON,
    STEP_PROTOCOL,
    STN,
    THALAMIC_RELAY,
)
from tests.agent_evals import _ground_truth as gt


def test_passive_resistance_matches_the_membrane_test() -> None:
    """The leak sets the resistance that a passive test pulse measures."""
    neuron = gt.preset_neuron(CORTICAL_PYRAMIDAL)
    measured = run_membrane_test(neuron).input_resistance
    assert gt.passive_resistance(neuron) == pytest.approx(measured, rel=0.01)


def test_rheobase_separates_silent_from_firing_steps() -> None:
    """The neuron fires at the rheobase and not slightly below it."""
    neuron = gt.preset_neuron(SQUID_GIANT_AXON)
    rheobase = gt.rheobase(neuron, 20.0)
    for current, fires in ((rheobase, True), (rheobase - 0.02, False)):
        aps = analyze_run_aps(gt.run_step(neuron, current))
        assert (aps.per_sweep[0].spike_count > 0) is fires


def test_spike_times_match_the_detected_spikes() -> None:
    """Zero crossings find every spike, also at a very high rate."""
    run = gt.run_step(gt.preset_neuron(FAST_SPIKING_INTERNEURON), 100.0)
    assert len(gt.spike_times(run)) == analyze_run_aps(run).per_sweep[0].spike_count


def test_spontaneous_rate_matches_the_mean_interval() -> None:
    """The settled rate of a pacemaker agrees with the detected spikes."""
    neuron = gt.preset_neuron(STN)
    run = gt.run_step(neuron, 0.0, duration=5000.0, post=0.0)
    mean_isi = analyze_run_aps(run).per_sweep[0].mean_isi
    assert mean_isi is not None
    assert gt.spontaneous_rate(neuron) == pytest.approx(1000.0 / mean_isi, rel=0.05)
    assert gt.spontaneous_rate(gt.preset_neuron(SQUID_GIANT_AXON)) == 0.0


@pytest.mark.parametrize(
    ("name", "current"), [(FAST_SPIKING_INTERNEURON, 100.0), (CORTICAL_PYRAMIDAL, 15.0)]
)
def test_fires_until_end_matches_the_fi_point(name: str, current: float) -> None:
    """Sustained firing and depolarization block are told apart."""
    neuron = gt.preset_neuron(name)
    aps = analyze_run_aps(gt.run_step(neuron, current)).per_sweep[0]
    point = compute_fi_point(aps, current, 50.0, 550.0)
    assert gt.fires_until_end(neuron, current) is point.fires_throughout


@pytest.mark.parametrize(
    ("name", "current", "holding"),
    [
        (THALAMIC_RELAY, -4.0, 0.0),
        (FAST_SPIKING_INTERNEURON, -10.0, 0.0),
        (PURKINJE, -1.0, -3.0),
    ],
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


def test_adaptation_index_matches_the_analysis() -> None:
    """The index from zero crossings agrees with the library's."""
    neuron = gt.preset_neuron(CA1_PYRAMIDAL)
    curve = analyze_run_sfa(gt.run_step(neuron, 12.0)).curve
    assert curve is not None
    index = gt.adaptation_index(neuron, 12.0)
    assert index == pytest.approx(curve.adaptation_index, abs=0.01)


def test_peak_inward_voltage_matches_the_iv_curve() -> None:
    """The voltage of the largest inward current agrees with the I-V analysis."""
    neuron = gt.preset_neuron(CA1_PYRAMIDAL)
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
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
    neuron = gt.preset_neuron(CA1_PYRAMIDAL)
    assert 0 < gt.steady_resistance(neuron, -0.5) < gt.passive_resistance(neuron)


def test_follows_pulses_depends_on_frequency() -> None:
    """The squid axon follows slow pulses and skips fast ones."""
    neuron = gt.preset_neuron(SQUID_GIANT_AXON)
    assert gt.follows_pulses(neuron, 60.0, 1.0, 50.0)
    assert not gt.follows_pulses(neuron, 60.0, 1.0, 400.0)


def test_fi_slope_matches_the_rates_from_spike_times() -> None:
    """The slope agrees with a line through independently counted rates."""
    neuron = gt.preset_neuron(CA1_PYRAMIDAL)
    steps = np.arange(10.0, 31.0, 5.0)
    rates = [
        1000.0 / np.diff(gt.spike_times(gt.run_step(neuron, step))).mean()
        for step in steps
    ]
    slope = np.polyfit(steps, rates, 1)[0]
    assert gt.fi_slope(neuron, 10.0, 30.0, 5.0) == pytest.approx(slope, rel=0.02)


def test_resonance_frequency_matches_a_chirp() -> None:
    """Sinusoids and a slow chirp find the same broad impedance peak."""
    neuron = gt.preset_neuron(CA1_PYRAMIDAL)
    chirp = gt.run_current(
        neuron,
        CHIRP_PROTOCOL,
        dc_offset=0.0,
        amplitude=0.1,
        start_frequency=0.5,
        end_frequency=30.0,
        pre_stimulus_duration=0.0,
        stimulus_duration=8000.0,
        post_stimulus_duration=0.0,
    )
    measured = gt.resonance_frequency(neuron, 0.1)
    expected = analyze_impedance(chirp).resonance_frequency
    assert measured == pytest.approx(expected, abs=2.0)


def test_half_width_measures_every_preset() -> None:
    """The narrowest spike belongs to the preset with the smallest half-width."""
    assert 0.1 < gt.half_width(gt.preset_neuron(FAST_SPIKING_INTERNEURON), 30.0) < 1.0
    assert gt.narrowest_spike() == FAST_SPIKING_INTERNEURON


def test_inactivation_midpoint_is_physiological() -> None:
    """Half of the Na⁺ channels inactivate well below 0 mV."""
    neuron = gt.preset_neuron(CORTICAL_PYRAMIDAL)
    assert -80.0 < gt.inactivation_midpoint(neuron, CORTICAL_PYRAMIDAL) < -30.0


_NO_SODIUM = {"g_Na": 0.0, "g_NaP": 0.0}


@pytest.mark.parametrize(
    ("measure", "message"),
    [
        (
            lambda: gt.half_width(gt.preset_neuron(SQUID_GIANT_AXON), 0.0),
            "no half-width",
        ),
        (
            lambda: gt.fi_slope(gt.preset_neuron(SQUID_GIANT_AXON), 0.0, 1.0, 0.5),
            "too few steps",
        ),
        (
            lambda: gt.inactivation_midpoint(
                gt.preset_neuron(CORTICAL_PYRAMIDAL, **_NO_SODIUM), CORTICAL_PYRAMIDAL
            ),
            "did not converge",
        ),
        (
            lambda: gt.resonance_frequency(
                gt.preset_neuron(FAST_SPIKING_INTERNEURON), 0.25
            ),
            "no resonance",
        ),
        (
            lambda: gt.resonance_frequency(gt.preset_neuron(STN), 0.25),
            "fires",
        ),
        (
            lambda: gt.adaptation_index(gt.preset_neuron(SQUID_GIANT_AXON), 0.0),
            "only 0 spikes",
        ),
        (lambda: gt.steady_resistance(gt.preset_neuron(STN), -0.5), "spikes"),
        (lambda: gt.rebound_spikes(gt.preset_neuron(STN), -0.1), "fires"),
        (lambda: gt.sag_ratio(gt.preset_neuron(PURKINJE), -1.0), "spikes"),
        (lambda: gt.rheobase(gt.preset_neuron(SQUID_GIANT_AXON), 1.0), "no rheobase"),
        (
            lambda: gt.follows_pulses(
                gt.preset_neuron(SQUID_GIANT_AXON), 0.5, 1.0, 4.0
            ),
            "too short",
        ),
        (
            lambda: gt.peak_inward_voltage(
                gt.preset_neuron(CORTICAL_PYRAMIDAL, **_NO_SODIUM), -70.0
            ),
            "no inward current",
        ),
    ],
    ids=[
        "half-width",
        "slope",
        "inactivation",
        "resonance-low-pass",
        "resonance-firing",
        "adaptation",
        "resistance",
        "rebound",
        "sag",
        "rheobase",
        "pulses",
        "peak-inward",
    ],
)
def test_undefined_measurement_raises(
    measure: Callable[[], float], message: str
) -> None:
    """A measurement that is not defined is an error, not a misleading value."""
    with pytest.raises(ValueError, match=message):
        measure()


def test_slow_regular_firing_counts_as_sustained() -> None:
    """Long intervals between spikes are not mistaken for a stop."""
    assert gt.fires_until_end(gt.preset_neuron(CORTICAL_PYRAMIDAL), 1.0)
