"""E2E tests for the analysis figures a run produces.

Each run builds its analysis figures in the executor step; these tests check
which figures each kind of run fills, that the handlers which reset analysis
also empty the figures, and that the raw sweep traces behind the phase plane
stay off the state the browser receives.
"""

import dataclasses
from typing import Any

import pytest

from neuroclamp.constants import (
    ACTION_POTENTIAL,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    IV_CURVE,
    SQUID_GIANT_AXON,
    STEADY_STATE_INACTIVATION,
    STN,
    TRN,
)
from neuroclamp_ui.state._sweep_executor import _AnalysisFigures
from neuroclamp_ui.state.analysis import AnalysisState
from tests.e2e.conftest import (
    StateTree,
    patch_get_state,
    run_flow,
    simulate_and_apply,
)

#: Every analysis figure var on AnalysisState.
_FIGURES = tuple(
    f"{field.name}_figure" for field in dataclasses.fields(_AnalysisFigures)
)


def _filled(tree: StateTree) -> set[str]:
    """Return the names of the analysis figures that hold a plot.

    Args:
        tree: The state tree after a run.

    Returns:
        The figure var names whose figure has at least one trace.
    """
    return {name for name in _FIGURES if getattr(tree.analysis, name).get("data")}


def _longest_sequence(value: Any) -> int:
    """Return the length of the longest list or tuple nested inside *value*.

    Args:
        value: A JSON-like value: dicts, lists, tuples and scalars.

    Returns:
        The largest list or tuple length found, or 0 when there is none.
    """
    if isinstance(value, dict):
        return max((_longest_sequence(v) for v in value.values()), default=0)
    if isinstance(value, (list, tuple)):
        inner = max((_longest_sequence(v) for v in value), default=0)
        return max(len(value), inner)
    return 0


def test_every_analysis_figure_has_an_empty_state_var(state_tree: StateTree) -> None:
    """Each figure the executor builds has an AnalysisState var, empty at first.

    Args:
        state_tree: A fresh state tree.
    """
    for name in _FIGURES:
        assert getattr(state_tree.analysis, name) == {}, name


async def test_fi_curve_fills_fi_and_phase_plane_figures(state_tree: StateTree) -> None:
    """A multi-sweep current-clamp run plots F-I, SFA and one phase trace per sweep."""
    result = await run_flow(
        state_tree, neuron_preset=SQUID_GIANT_AXON, protocol_preset=FI_CURVE
    )

    filled = _filled(state_tree)
    assert {"fi_figure", "sfa_figure", "phase_plane_figure"} <= filled
    assert not filled & {"iv_figure", "gv_figure", "inactivation_figure"}
    assert len(state_tree.analysis.phase_plane_figure["data"]) == len(result.sweeps)


async def test_iv_curve_fills_voltage_clamp_figures(state_tree: StateTree) -> None:
    """An I-V run plots I-V, g-V and τ-V, and has no phase plane."""
    await run_flow(state_tree, neuron_preset=SQUID_GIANT_AXON, protocol_preset=IV_CURVE)

    filled = _filled(state_tree)
    assert {"iv_figure", "gv_figure", "tau_v_figure"} <= filled
    assert "phase_plane_figure" not in filled
    assert not state_tree.analysis.has_phase_plane_data


async def test_inactivation_fills_only_its_own_curve(state_tree: StateTree) -> None:
    """Steady-state inactivation plots h∞ without g-V or τ-V."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=STEADY_STATE_INACTIVATION,
    )

    filled = _filled(state_tree)
    assert "inactivation_figure" in filled
    assert not filled & {"gv_figure", "tau_v_figure"}


async def test_hyperpolarization_steps_fill_sag_figure(state_tree: StateTree) -> None:
    """Hyperpolarizing steps plot the sag and rebound figure."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=HYPERPOLARIZATION_STEPS,
    )

    assert "hyperpolarization_figure" in _filled(state_tree)
    layout = state_tree.analysis.hyperpolarization_figure["layout"]
    assert layout["yaxis"]["title"]["text"] == "Sag ratio"


async def test_chirp_impedance_figure_follows_availability(
    state_tree: StateTree,
) -> None:
    """A subthreshold chirp plots impedance; a spiking chirp leaves it empty."""
    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.neuron.load_neuron_preset(SQUID_GIANT_AXON)]
        [_ async for _ in state_tree.protocol.load_protocol_preset(FREQUENCY_RESPONSE)]
    state_tree.protocol.dc_offset = 0.0
    state_tree.protocol.amplitude = 1.0
    simulate_and_apply(state_tree)
    assert "impedance_figure" in _filled(state_tree)

    state_tree.protocol.dc_offset = 30.0
    state_tree.protocol.amplitude = 10.0
    simulate_and_apply(state_tree)
    assert state_tree.analysis.impedance_figure == {}
    assert state_tree.analysis.impedance_unavailable_reason


async def test_stored_traces_leave_analysis_figures_alone(
    state_tree: StateTree,
) -> None:
    """Storing and clearing reference traces does not change the analysis plots."""
    await run_flow(state_tree, neuron_preset=SQUID_GIANT_AXON, protocol_preset=FI_CURVE)
    before = {name: getattr(state_tree.analysis, name) for name in _FIGURES}

    state_tree.sim._do_store_trace()
    state_tree.sim._do_clear_stored_traces()

    assert {name: getattr(state_tree.analysis, name) for name in _FIGURES} == before


async def test_loading_a_protocol_preset_empties_analysis_figures(
    state_tree: StateTree,
) -> None:
    """Loading another protocol preset clears the previous run's plots."""
    await run_flow(state_tree, neuron_preset=SQUID_GIANT_AXON, protocol_preset=FI_CURVE)
    assert _filled(state_tree)

    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.protocol.load_protocol_preset(ACTION_POTENTIAL)]

    assert _filled(state_tree) == set()


async def test_browser_state_carries_no_sweep_traces(state_tree: StateTree) -> None:
    """No analysis var sent to the browser holds a sweep-length list of samples.

    The phase-plane figure needs every sweep's full voltage and dV/dt traces;
    those stay on the server, and the browser receives only the figure.
    """
    result = await run_flow(
        state_tree, neuron_preset=SQUID_GIANT_AXON, protocol_preset=FI_CURVE
    )
    samples = len(result.sweeps[0].voltage)

    frontend_vars = set(AnalysisState.base_vars) | set(AnalysisState.computed_vars)
    for name in frontend_vars:
        value = getattr(state_tree.analysis, name)
        assert _longest_sequence(value) < samples, name


@pytest.mark.parametrize(("neuron_preset", "hold"), [(STN, -2.0), (TRN, -0.25)])
async def test_held_pacemaker_shows_a_sag_ratio_and_the_hold_ends_with_the_preset(
    neuron_preset: str,
    hold: float,
    state_tree: StateTree,
) -> None:
    """The preset's hold gives a ratio at every step, then is cleared.

    Args:
        neuron_preset: Name of the neuron preset.
        hold: The preset's holding current, in µA/cm².
        state_tree: The linked UI substates.
    """
    await run_flow(
        state_tree,
        neuron_preset=neuron_preset,
        protocol_preset=HYPERPOLARIZATION_STEPS,
    )
    assert state_tree.protocol.holding_current == hold
    sag = state_tree.analysis.hyperpolarization_figure["data"][0]
    assert sag["name"] == "Sag ratio"
    assert len(sag["y"]) == 5
    assert None not in list(sag["y"])

    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.protocol.load_protocol_preset(FI_CURVE)]
    assert state_tree.protocol.holding_current == 0.0
