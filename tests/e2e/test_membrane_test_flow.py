"""E2E tests for the membrane test readout in the analysis panel."""

from neuroclamp.constants import SQUID_GIANT_AXON
from neuroclamp_ui.state import SimulationState
from tests.e2e.conftest import BackgroundSelf, StateTree, patch_get_state


async def _run_membrane_test(tree: StateTree) -> None:
    """Run the real ``run_membrane_test`` handler.

    Args:
        tree: State tree to run in.
    """
    async with patch_get_state(tree):
        await SimulationState.run_membrane_test.fn(BackgroundSelf(tree.sim))


async def test_membrane_test_shows_dashes_only_without_leak(
    state_tree: StateTree,
) -> None:
    """Removing the leak shows dashes, and restoring it the measured values.

    Args:
        state_tree: Fresh state tree.
    """
    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.neuron.load_neuron_preset(SQUID_GIANT_AXON)]
    analysis = state_tree.analysis

    await _run_membrane_test(state_tree)
    assert analysis.mt_time_constant == "3.33"
    assert analysis.mt_membrane_capacitance == "1.00"

    state_tree.neuron.nal_g_max = 0.0
    state_tree.neuron.kl_g_max = 0.0
    await _run_membrane_test(state_tree)
    assert analysis.mt_input_resistance == "—"
    assert analysis.mt_time_constant == "—"
    assert analysis.mt_membrane_capacitance == "—"

    state_tree.neuron.kl_g_max = 0.5
    await _run_membrane_test(state_tree)
    assert analysis.mt_time_constant == "2.00"
    assert analysis.mt_membrane_capacitance == "1.00"
