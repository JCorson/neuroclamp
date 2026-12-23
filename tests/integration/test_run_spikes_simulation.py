"""Run-level spike analyses on simulated preset runs."""

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    analyze_aps,
    analyze_run_aps,
    analyze_run_bursts,
    analyze_run_sfa,
    build_protocol_from_preset,
    detect_spontaneous_firing,
    simulate_current_clamp,
    starting_state,
)
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    FI_CURVE,
    PURKINJE,
    SQUID_GIANT_AXON,
)
from neuroclamp.presets import NEURON_PRESETS


def _simulate_preset_run(neuron_preset: str, protocol_preset: str) -> ClampRun:
    """Simulate a neuron preset under a protocol preset into a run.

    Args:
        neuron_preset: Key in ``NEURON_PRESETS``.
        protocol_preset: Key in ``PROTOCOL_PRESETS``.

    Returns:
        The run, built from the neuron at rest and the preset's protocol.
    """
    neuron = NEURON_PRESETS[neuron_preset]()
    protocol = build_protocol_from_preset(protocol_preset, neuron_preset)
    results = simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=starting_state(neuron)
    )
    return ClampRun(neuron=neuron, protocol=protocol, results=results)


@pytest.fixture(scope="module")
def cortical_run() -> ClampRun:
    """Simulate the cortical pyramidal neuron's F-I family once per module.

    Returns:
        The run.
    """
    return _simulate_preset_run(CORTICAL_PYRAMIDAL, FI_CURVE)


def test_cortical_pooled_means_equal_the_per_sweep_spikes(
    cortical_run: ClampRun,
) -> None:
    """The pooled means equal means over the spikes of each sweep's own analysis."""
    result = analyze_run_aps(cortical_run)
    per_sweep = [
        analyze_aps(cortical_run.results["time"][i], cortical_run.results["voltage"][i])
        for i in range(cortical_run.protocol.n_sweeps)
    ]
    spikes = [s for ap in per_sweep for s in ap.spikes]
    assert result.spike_count == len(spikes) > 0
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
    ahps = [s.ahp_depth for s in spikes if s.ahp_depth is not None]
    assert result.mean_ahp_depth == pytest.approx(np.mean(ahps))
    assert result.mean_isi is None
    assert result.firing_rate is None


def test_cortical_default_sweep_is_the_most_spiking(cortical_run: ClampRun) -> None:
    """SFA and burst analysis default to the sweep with the most spikes."""
    counts = [ap.spike_count for ap in analyze_run_aps(cortical_run).per_sweep]
    expected = max(range(len(counts)), key=lambda i: (counts[i], i))
    sfa = analyze_run_sfa(cortical_run)
    bursts = analyze_run_bursts(cortical_run)
    assert sfa.sweep_index == bursts.sweep_index == expected
    assert sfa.spike_count == bursts.spike_count == counts[expected]
    assert sfa.curve is not None


@pytest.mark.parametrize(
    ("neuron_preset", "fires"), [(PURKINJE, True), (SQUID_GIANT_AXON, False)]
)
def test_spontaneous_firing_of_presets(neuron_preset: str, fires: bool) -> None:
    """A Purkinje neuron fires before the stimulus; a squid axon never does.

    Args:
        neuron_preset: Key in ``NEURON_PRESETS``.
        fires: Whether the neuron fires spontaneously.
    """
    run = _simulate_preset_run(neuron_preset, FI_CURVE)
    result = detect_spontaneous_firing(run)
    assert result.fires_spontaneously is fires
    assert len(result.spike_counts) == run.protocol.n_sweeps
    if fires:
        assert result.spike_counts[0] >= 1
    else:
        assert result.spike_counts == [0] * run.protocol.n_sweeps
