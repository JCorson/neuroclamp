"""Integration tests for neuroclamp.analysis.ap_metrics with real HH simulations.

Verifies spike detection, ISI statistics, and parameter sensitivity when applied
to voltage traces produced by simulate_current_clamp.
Unit tests with synthetic traces live in tests/unit/test_ap_metrics.py.
"""

import numpy as np
import pytest

import neuroclamp
from neuroclamp.analysis import analyze_fi, estimate_rheobase
from neuroclamp.analysis.ap_metrics import (
    analyze_aps,
    analyze_aps_from_result,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CURRENT_CLAMP,
    FAST_SPIKING_INTERNEURON,
    FI_CURVE,
    PURKINJE,
    REPETITIVE_FIRING,
    SQUID_GIANT_AXON,
    STN,
    TRN,
)
from tests._crossings import upward_crossings
from tests._stimuli import current_step

_DT = 0.025  # ms, matches SIM_SAMPLING_FREQ = 40 kHz


def _stimulus(duration_ms: float, amp: float, start_ms: float, stop_ms: float):
    """Build a step-current stimulus array.

    Args:
        duration_ms: Total duration in ms.
        amp: Current amplitude (µA/cm²).
        start_ms: Step start time in ms.
        stop_ms: Step end time in ms.

    Returns:
        1-D numpy array of stimulus values.
    """
    s = np.zeros(int(duration_ms / _DT))
    s[int(start_ms / _DT) : int(stop_ms / _DT)] = amp
    return s


# ---------------------------------------------------------------------------
# Multiple spikes
# ---------------------------------------------------------------------------


def test_multiple_spikes_hh_model(hh_model):
    """Suprathreshold current on the HH model produces multiple detected spikes."""
    stimulus = _stimulus(100.0, 20.0, 10.0, 90.0)
    result_sim = neuroclamp.simulate_current_clamp(hh_model, stimulus)
    analysis = analyze_aps_from_result(result_sim)

    assert analysis.spike_count > 1
    assert len(analysis.spikes) == analysis.spike_count
    assert len(analysis.isis) == analysis.spike_count - 1
    assert analysis.mean_isi is not None
    assert analysis.firing_rate is not None
    assert analysis.firing_rate == pytest.approx(1000.0 / analysis.mean_isi, rel=1e-6)


def test_isi_length_consistent_with_spike_count(hh_model):
    """ISI list has exactly spike_count - 1 entries."""
    stimulus = _stimulus(100.0, 20.0, 10.0, 90.0)
    result_sim = neuroclamp.simulate_current_clamp(hh_model, stimulus)
    analysis = analyze_aps_from_result(result_sim)

    assert len(analysis.isis) == max(0, analysis.spike_count - 1)


def test_firing_rate_from_isi(hh_model):
    """Firing rate equals 1000 / mean_isi when multiple spikes are present."""
    stimulus = _stimulus(150.0, 15.0, 10.0, 140.0)
    result_sim = neuroclamp.simulate_current_clamp(hh_model, stimulus)
    analysis = analyze_aps_from_result(result_sim)

    assert analysis.spike_count >= 2
    assert analysis.mean_isi is not None
    assert analysis.firing_rate == pytest.approx(1000.0 / analysis.mean_isi, rel=1e-6)


# ---------------------------------------------------------------------------
# Parameter sensitivity
# ---------------------------------------------------------------------------


def test_high_dvdt_threshold_reduces_detections(hh_model):
    """A higher dvdt_threshold detects fewer or equal spikes than a lower one."""
    stimulus = _stimulus(100.0, 20.0, 10.0, 90.0)
    result_sim = neuroclamp.simulate_current_clamp(hh_model, stimulus)

    low = analyze_aps_from_result(result_sim, dvdt_threshold=10.0)
    high = analyze_aps_from_result(result_sim, dvdt_threshold=100.0)

    assert high.spike_count <= low.spike_count


# ---------------------------------------------------------------------------
# analyze_aps_from_result
# ---------------------------------------------------------------------------


def test_analyze_aps_from_result_matches_direct_call(hh_model):
    """analyze_aps_from_result matches calling analyze_aps with extracted arrays."""
    stimulus = _stimulus(80.0, 20.0, 5.0, 75.0)
    result_sim = neuroclamp.simulate_current_clamp(hh_model, stimulus)

    via_result = analyze_aps_from_result(result_sim)
    direct = analyze_aps(result_sim["time"], result_sim["voltage"])

    assert via_result.spike_count == direct.spike_count
    assert via_result.mean_peak_voltage == pytest.approx(
        direct.mean_peak_voltage or 0.0, abs=1e-9
    )
    assert via_result.firing_rate == pytest.approx(direct.firing_rate or 0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Spike counts of the presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "protocol_name",
    [
        name
        for name, preset in neuroclamp.PROTOCOL_PRESETS.items()
        if preset["clamp_mode"] == CURRENT_CLAMP
    ],
)
@pytest.mark.parametrize("neuron_name", list(neuroclamp.NEURON_PRESETS))
def test_every_preset_spike_is_detected(neuron_name: str, protocol_name: str):
    """Each sweep has one spike per rise through the minimum spike height.

    The level is -20 mV rather than 0 mV because the Purkinje, SNc and STN
    presets have spikes that peak between the two.
    """
    neuron = neuroclamp.NEURON_PRESETS[neuron_name]()
    protocol = neuroclamp.build_protocol_from_preset(protocol_name, neuron_name)
    results = neuroclamp.simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=neuroclamp.starting_state(neuron)
    )

    detected = [analyze_aps_from_result(sweep).spike_count for sweep in results]

    assert detected == [upward_crossings(sweep["voltage"], -20.0) for sweep in results]


def test_every_spike_is_detected_with_a_strong_current():
    """Every spike counts when a TRN neuron is driven far above rheobase."""
    neuron = neuroclamp.NEURON_PRESETS[TRN]()
    stimulus = current_step(60.0, pre_ms=10.0, stimulus_ms=100.0, post_ms=20.0)
    result = neuroclamp.simulate_current_clamp(
        neuron, stimulus, initial_state=neuroclamp.starting_state(neuron)
    )

    crossings = upward_crossings(result["voltage"], -20.0)
    assert crossings > 40
    assert analyze_aps_from_result(result).spike_count == crossings


# ---------------------------------------------------------------------------
# Thresholds when the current alone exceeds the dV/dt threshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("neuron_name", "current", "spike_index", "expected"),
    [
        (FAST_SPIKING_INTERNEURON, 40.0, 0, -44.0),
        (CA1_PYRAMIDAL, 24.0, 0, -45.6),
        (CA1_PYRAMIDAL, 27.0, 0, -45.0),
        (CA1_PYRAMIDAL, 30.0, 0, -44.9),
        (PURKINJE, 20.0, 1, -48.2),
        (PURKINJE, 17.5, -1, -39.2),
    ],
)
def test_fi_curve_threshold_is_at_the_upstroke(
    neuron_name: str, current: float, spike_index: int, expected: float
):
    """Strongly driven spikes of the F-I presets have their threshold at the upstroke.

    The current charges the membrane at 20 mV/ms or more before the first five.
    The Purkinje step at 17.5 uA/cm2 ends partway up the last spike, whose
    threshold matches that of the spikes before it.
    """
    protocol = neuroclamp.build_protocol_from_preset(FI_CURVE, neuron_name)
    run = _fi_run(neuron_name, protocol)
    sweep = run.results[protocol.step_levels.index(current)]

    spike = analyze_aps_from_result(sweep).spikes[spike_index]

    assert spike.threshold_voltage == pytest.approx(expected, abs=1.0)


@pytest.mark.parametrize("current", [24.0, 25.0, 28.0, 30.0, 35.0])
def test_threshold_of_a_slow_upstroke_after_a_step_edge(current: float):
    """A step onto a firing STN neuron does not move the threshold to its edge.

    The upstroke peaks near 60 mV/ms, only about three times the rate at which
    the current charges the membrane from -53 mV, the voltage at the step edge.
    """
    neuron = neuroclamp.NEURON_PRESETS[STN]()
    stimulus = current_step(current, pre_ms=80.0, stimulus_ms=40.0, post_ms=20.0)
    result = neuroclamp.simulate_current_clamp(
        neuron, stimulus, initial_state=neuroclamp.starting_state(neuron)
    )

    spikes = analyze_aps_from_result(result).spikes
    first = next(s for s in spikes if s.peak_time > 80.0)

    assert -47.0 < first.threshold_voltage < -38.0


def test_threshold_of_a_fast_spike_whose_step_ends_early_in_the_upstroke():
    """The slowing when a step ends is not taken for the end of charging.

    This Purkinje step ends partway up a spike, whose threshold matches that of
    the spikes before it.
    """
    neuron = neuroclamp.NEURON_PRESETS[PURKINJE]()
    stimulus = current_step(26.0, pre_ms=32.0, stimulus_ms=40.0, post_ms=68.0)
    result = neuroclamp.simulate_current_clamp(
        neuron, stimulus, initial_state=neuroclamp.starting_state(neuron)
    )

    spikes = analyze_aps_from_result(result).spikes
    last = next(s for s in spikes if s.upstroke_start_time < 72.0 < s.peak_time)

    before = spikes[last.index - 1].threshold_voltage
    assert last.threshold_voltage == pytest.approx(before, abs=1.5)


@pytest.mark.parametrize("neuron_name", list(neuroclamp.NEURON_PRESETS))
def test_thresholds_tolerate_slight_recording_noise(neuron_name: str):
    """Noise of 0.05 mV moves nine in ten thresholds of a train by under 1.5 mV."""
    neuron = neuroclamp.NEURON_PRESETS[neuron_name]()
    protocol = neuroclamp.build_protocol_from_preset(REPETITIVE_FIRING, neuron_name)
    sweep = neuroclamp.simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=neuroclamp.starting_state(neuron)
    )[0]
    clean = [s.threshold_voltage for s in analyze_aps_from_result(sweep).spikes]
    assert clean

    errors = []
    for seed in range(3):
        noise = np.random.default_rng(seed).normal(0.0, 0.05, len(sweep["voltage"]))
        noisy = analyze_aps(sweep["time"], sweep["voltage"] + noise).spikes
        assert len(noisy) == len(clean)
        errors += [abs(s.threshold_voltage - v) for s, v in zip(noisy, clean)]

    assert np.percentile(errors, 90) < 1.5


# ---------------------------------------------------------------------------
# Spikes at the edges of the stimulus window
# ---------------------------------------------------------------------------


def _fi_run(neuron_name: str, protocol) -> neuroclamp.ClampRun:
    """Run a current-step protocol on a neuron preset from its starting state.

    Args:
        neuron_name: Neuron preset name.
        protocol: The current-step protocol record.

    Returns:
        The run.
    """
    neuron = neuroclamp.NEURON_PRESETS[neuron_name]()
    results = neuroclamp.simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=neuroclamp.starting_state(neuron)
    )
    return neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)


def test_fi_counts_a_spike_rising_when_the_step_ends():
    """A spike whose upstroke starts within the step belongs to the step.

    The Purkinje sweep at 17.5 uA/cm2 ends partway up a spike, which peaks
    after the step.
    """
    protocol = neuroclamp.build_protocol_from_preset(FI_CURVE, PURKINJE)
    run = _fi_run(PURKINJE, protocol)
    point = next(p for p in analyze_fi(run).points if p.current_step == 17.5)
    sweep = run.results[protocol.step_levels.index(17.5)]
    end = protocol.pre_stimulus_duration + protocol.stimulus_duration

    spikes = analyze_aps_from_result(sweep).spikes
    rising = [s for s in spikes if s.upstroke_start_time <= end < s.peak_time]

    assert len(rising) == 1
    fired_by_then = rising[0].index + 1
    assert point.pre_stimulus_spike_count + point.spike_count == fired_by_then


def test_rheobase_of_a_step_shorter_than_the_upstroke():
    """A brief step that evokes a spike after it ends is a firing step."""
    protocol = neuroclamp.CurrentStepProtocol(
        sampling_frequency=40000.0,
        pre_stimulus_duration=20.0,
        stimulus_duration=0.5,
        post_stimulus_duration=40.0,
        min_stimulus=0.0,
        max_stimulus=60.0,
        stimulus_step=10.0,
    )

    fi = analyze_fi(_fi_run(SQUID_GIANT_AXON, protocol))

    assert estimate_rheobase(fi).rheobase == pytest.approx(30.0)
