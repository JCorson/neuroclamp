"""E2E tests for the current-clamp simulation pipeline.

Each test drives: neuron preset → protocol preset → simulate → assert on
sweep count and analysis population.  The Reflex runtime is not needed;
all handlers are called directly on bare state instances.
"""

import pytest

from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    PURKINJE,
    RAMP_PROTOCOL,
    REPETITIVE_FIRING,
    SQUID_GIANT_AXON,
    THALAMIC_RELAY,
)
from tests.e2e.conftest import (
    StateTree,
    patch_get_state,
    run_flow,
    simulate_and_apply,
)


@pytest.mark.parametrize(
    "neuron_preset",
    [
        SQUID_GIANT_AXON,
        FAST_SPIKING_INTERNEURON,
        CORTICAL_PYRAMIDAL,
        PURKINJE,
        DOPAMINERGIC,
        THALAMIC_RELAY,
    ],
)
async def test_action_potential_preset_produces_sweep(
    state_tree: StateTree, neuron_preset: str
) -> None:
    """Running the Action Potential preset on each neuron produces exactly one sweep."""
    result = await run_flow(
        state_tree,
        neuron_preset=neuron_preset,
        protocol_preset=ACTION_POTENTIAL,
    )

    assert len(result.sweeps) == 1
    assert len(state_tree.sim._current_sweeps) == 1
    assert state_tree.sim.sim_token != ""


@pytest.mark.parametrize(
    "neuron_preset",
    [
        SQUID_GIANT_AXON,
        FAST_SPIKING_INTERNEURON,
        CORTICAL_PYRAMIDAL,
    ],
)
async def test_action_potential_preset_populates_ap_summary(
    state_tree: StateTree, neuron_preset: str
) -> None:
    """The Action Potential preset populates ap_summary with expected keys after run."""
    await run_flow(
        state_tree,
        neuron_preset=neuron_preset,
        protocol_preset=ACTION_POTENTIAL,
    )

    summary = state_tree.analysis.ap_summary
    expected_keys = {
        "spike_count",
        "mean_threshold_voltage",
        "mean_peak_voltage",
        "mean_rise_time",
        "mean_half_width",
        "firing_rate",
    }
    assert expected_keys.issubset(summary.keys())


async def test_squid_action_potential_spikes(state_tree: StateTree) -> None:
    """Squid giant axon with Action Potential preset fires exactly one spike."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )

    spike_count = int(state_tree.analysis.ap_summary.get("spike_count", "0"))
    assert spike_count == 1


async def test_repetitive_firing_preset_produces_sweep(state_tree: StateTree) -> None:
    """Repetitive Firing protocol produces exactly one sweep."""
    result = await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=REPETITIVE_FIRING,
    )

    assert len(result.sweeps) == 1
    assert len(state_tree.sim._current_sweeps) == 1


async def test_repetitive_firing_populates_phase_plane(state_tree: StateTree) -> None:
    """Repetitive Firing protocol produces a phase-plane figure after the run."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=REPETITIVE_FIRING,
    )

    assert state_tree.analysis.has_phase_plane_data
    assert len(state_tree.analysis.phase_plane_figure["data"]) == 1


async def test_subthreshold_chirp_populates_impedance(state_tree: StateTree) -> None:
    """A subthreshold chirp through the full pipeline populates impedance_data.

    Loads the Frequency Response (chirp) preset on the squid axon, then dials
    the chirp down to a subthreshold amplitude so ``analyze_impedance`` has a
    valid linear response to work with.
    """
    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.neuron.load_neuron_preset(SQUID_GIANT_AXON)]
        [_ async for _ in state_tree.protocol.load_protocol_preset(FREQUENCY_RESPONSE)]
    state_tree.protocol.dc_offset = 0.0
    state_tree.protocol.amplitude = 1.0

    simulate_and_apply(state_tree)

    impedance = state_tree.analysis.impedance_data
    assert impedance != {}
    expected_keys = {
        "frequencies",
        "magnitude",
        "phase",
        "resonance_frequency",
        "quality_factor",
        "peak_impedance",
        "units",
    }
    assert expected_keys.issubset(impedance.keys())
    assert len(impedance["frequencies"]) == len(impedance["magnitude"])
    assert len(impedance["frequencies"]) > 0


async def test_oversized_chirp_surfaces_unavailable_reason(
    state_tree: StateTree,
) -> None:
    """A chirp that drives sustained spiking populates an ``unavailable_reason``.

    With the tuned global default the squid axon now stays subthreshold, so we
    crank the chirp up explicitly to drive a suprathreshold-throughout
    response.  ``impedance_data`` carries the reason string but no
    ``frequencies`` key, so the panel falls through to the reason-aware
    placeholder.
    """
    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.neuron.load_neuron_preset(SQUID_GIANT_AXON)]
        [_ async for _ in state_tree.protocol.load_protocol_preset(FREQUENCY_RESPONSE)]
    state_tree.protocol.dc_offset = 30.0
    state_tree.protocol.amplitude = 10.0

    simulate_and_apply(state_tree)

    impedance = state_tree.analysis.impedance_data
    assert "frequencies" not in impedance
    assert "unavailable_reason" in impedance
    assert "spike-free segment" in impedance["unavailable_reason"]


async def test_action_potential_preset_leaves_impedance_empty(
    state_tree: StateTree,
) -> None:
    """A non-chirp protocol does not populate impedance_data."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )

    assert state_tree.analysis.impedance_data == {}


async def test_apply_simulation_clears_previous_analysis(
    state_tree: StateTree,
) -> None:
    """Running a simulation overwrites stale analysis from a previous run."""
    # Seed stale analysis data.
    state_tree.analysis.ap_summary = {"spike_count": "99"}

    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )

    # Stale value must be gone (fresh analysis written from the new run).
    assert state_tree.analysis.ap_summary.get("spike_count") != "99"


async def test_single_step_that_fires_bounds_the_rheobase(
    state_tree: StateTree,
) -> None:
    """A single firing step shows the rheobase as at or below its step."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )

    assert state_tree.analysis.ap_summary["rheobase"] == "≤ 10.00"


async def test_single_ramp_that_fires_shows_no_rheobase(
    state_tree: StateTree,
) -> None:
    """A ramp has no step level, so a firing ramp shows no rheobase."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    state_tree.protocol.protocol_type = RAMP_PROTOCOL
    state_tree.protocol.stimulus_duration = 100.0
    state_tree.protocol.start_current = 0.0
    state_tree.protocol.end_current = 20.0
    simulate_and_apply(state_tree)

    assert int(state_tree.analysis.ap_summary["spike_count"]) > 0
    assert state_tree.analysis.ap_summary["rheobase"] == "—"


async def test_thalamic_relay_hyperpolarization_steps_show_no_rheobase(
    state_tree: StateTree,
) -> None:
    """Rebound spikes after hyperpolarizing steps give no rheobase."""
    await run_flow(
        state_tree,
        neuron_preset=THALAMIC_RELAY,
        protocol_preset=HYPERPOLARIZATION_STEPS,
    )

    assert int(state_tree.analysis.ap_summary["spike_count"]) > 0
    assert state_tree.analysis.ap_summary["rheobase"] == "—"


async def test_thalamic_relay_family_pools_bursts_by_sweep(
    state_tree: StateTree,
) -> None:
    """An F-I family of a bursting neuron lists bursts by 1-based sweep number."""
    result = await run_flow(
        state_tree,
        neuron_preset=THALAMIC_RELAY,
        protocol_preset=FI_CURVE,
    )

    sweep_numbers = {m["sweep_index"] for m in state_tree.analysis.burst_metrics}
    assert sweep_numbers
    assert sweep_numbers <= set(range(1, len(result.sweeps) + 1))
    assert state_tree.analysis.burst_summary["burst_count"] == str(
        len(state_tree.analysis.burst_metrics)
    )


async def test_fi_curve_shows_the_slope(state_tree: StateTree) -> None:
    """The F-I Curve preset fills the slope and draws its fitted line."""
    await run_flow(
        state_tree,
        neuron_preset=CORTICAL_PYRAMIDAL,
        protocol_preset=FI_CURVE,
    )

    assert float(state_tree.analysis.ap_summary["fi_slope"]) > 0.0
    names = [trace["name"] for trace in state_tree.analysis.fi_figure["data"]]
    assert "Slope fit" in names
