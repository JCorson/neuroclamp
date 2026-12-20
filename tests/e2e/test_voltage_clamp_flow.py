"""E2E tests for the voltage-clamp simulation pipeline.

Exercises: VC preset loading → simulate → IV/GV analysis population.
"""

from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    SQUID_GIANT_AXON,
    STEADY_STATE_INACTIVATION,
)
from tests.e2e.conftest import (
    StateTree,
    patch_get_state,
    run_flow,
    simulate_and_apply,
)


async def test_iv_curve_preset_produces_multiple_sweeps(
    state_tree: StateTree,
) -> None:
    """The I-V Curve preset produces more than one sweep (multi-step protocol)."""
    result = await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )

    assert len(result.sweeps) > 1
    assert len(state_tree.sim._current_sweeps) > 1


async def test_iv_curve_preset_populates_iv_data(state_tree: StateTree) -> None:
    """The I-V Curve preset populates iv_data after run."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )

    iv = state_tree.analysis.iv_data
    assert iv != {}
    assert "voltages" in iv
    assert "peak_inward_currents" in iv
    assert len(iv["voltages"]) > 1


async def test_iv_curve_preset_populates_gv_data(state_tree: StateTree) -> None:
    """The I-V Curve preset populates gv_data for the squid axon (has Na channel)."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )

    gv = state_tree.analysis.gv_data
    assert gv != {}
    assert "voltages" in gv
    assert "g_normalized" in gv


async def test_blocked_sodium_channel_gives_no_gv_data(state_tree: StateTree) -> None:
    """With its Na channel blocked, the squid axon has no Na⁺ channel for a G-V.

    Its only other Na⁺ channel is the ungated leak, so no channel is chosen and
    the I-V curve still runs without a G-V curve.
    """
    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.neuron.load_neuron_preset(SQUID_GIANT_AXON)]
        [_ async for _ in state_tree.protocol.load_protocol_preset(IV_CURVE)]
    state_tree.neuron.na_g_max = 0.0

    simulate_and_apply(state_tree)

    assert state_tree.analysis.iv_data != {}
    assert state_tree.analysis.gv_data == {}


async def test_na_channel_activation_preset_produces_multi_sweep(
    state_tree: StateTree,
) -> None:
    """Na+ Channel Activation preset produces multiple sweeps."""
    result = await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=NA_CHANNEL_ACTIVATION,
    )

    assert len(result.sweeps) > 1


async def test_na_channel_activation_on_cortical_pyramidal(
    state_tree: StateTree,
) -> None:
    """Na+ Channel Activation on Cortical Pyramidal runs end-to-end without crashing.

    Cortical Pyramidal omits the HH-style core ``"K"`` channel, so its VC
    simulation has no ``IK`` / ``IKL`` / ``INaL`` columns and no
    ``n`` gate.  A multi-sweep protocol whose default visibility flags name
    those columns must still build its figure.  This exercises the whole
    pipeline.
    """
    result = await run_flow(
        state_tree,
        neuron_preset=CORTICAL_PYRAMIDAL,
        protocol_preset=NA_CHANNEL_ACTIVATION,
    )

    assert len(result.sweeps) > 1


async def test_voltage_clamp_clears_cc_analysis(state_tree: StateTree) -> None:
    """Running a VC simulation clears any stale current-clamp analysis fields."""
    # Seed stale CC analysis.
    state_tree.analysis.ap_metrics = [{"index": 0, "peak_voltage": "40"}]
    state_tree.analysis.ap_summary = {"spike_count": "5"}

    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )

    assert state_tree.analysis.ap_metrics == []
    assert state_tree.analysis.ap_summary == {}


async def test_voltage_clamp_sim_token_is_set(state_tree: StateTree) -> None:
    """Running a voltage-clamp simulation sets sim_token on SimulationState."""
    assert state_tree.sim.sim_token == ""

    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )

    assert state_tree.sim.sim_token != ""


async def test_steady_state_inactivation_preset_produces_multi_sweep(
    state_tree: StateTree,
) -> None:
    """The Steady-State Inactivation preset produces multiple sweeps."""
    result = await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=STEADY_STATE_INACTIVATION,
    )

    assert len(result.sweeps) > 1


async def test_steady_state_inactivation_preset_populates_inactivation_data(
    state_tree: StateTree,
) -> None:
    """The Steady-State Inactivation preset populates inactivation_data after run."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=STEADY_STATE_INACTIVATION,
    )

    inact = state_tree.analysis.inactivation_data
    assert inact != {}
    assert "prepulse_voltages" in inact
    assert "h_normalized" in inact
    assert len(inact["prepulse_voltages"]) > 1


async def test_steady_state_inactivation_preset_skips_iv_gv_and_tau_v(
    state_tree: StateTree,
) -> None:
    """The Inactivation protocol does not populate I-V, g-V or τ-V data.

    Those analyses treat the swept command voltage as the step voltage, which
    is false for the two-pulse protocol (the swept voltage is the conditioning
    prepulse), so they reject the run.
    """
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=STEADY_STATE_INACTIVATION,
    )

    assert state_tree.analysis.iv_data == {}
    assert state_tree.analysis.gv_data == {}
    assert state_tree.analysis.tau_v_data == {}


async def test_simulation_reports_phase_timings(
    state_tree: StateTree,
) -> None:
    """A run records where its time went.

    The simulation and figure times are parts of the total.
    """
    result = await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )

    assert result.simulation_ms > 0.0
    assert result.figure_ms > 0.0
    assert result.total_ms >= result.simulation_ms + result.figure_ms
