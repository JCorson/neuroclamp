"""Shared fixtures and helpers for headless e2e pipeline tests.

Each test in tests/e2e/ exercises a full user-facing flow — preset loading,
simulation, and analysis population — by calling real state-handler code
directly, without spinning up a Reflex dev server or browser.

The Reflex runtime guard requires PYTEST_CURRENT_TEST to be set before any
Reflex state classes are imported; this module sets it at import time.
"""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

# Reflex's State.__init__ checks for PYTEST_CURRENT_TEST to permit bare
# instantiation outside a live app; set it before any state imports.
os.environ.setdefault("PYTEST_CURRENT_TEST", "conftest::e2e")

import pytest  # noqa: E402

pytest.importorskip("reflex")

from neuroclamp_ui.state._sweep_executor import (  # noqa: E402
    _compute_simulation,
    _SimResult,
)
from tests._state_tree import StateTree  # noqa: E402
from tests._state_tree import patch_get_state as _patch_get_state  # noqa: E402


@pytest.fixture()
def state_tree() -> StateTree:
    """Provide a fresh StateTree for each test.

    Returns:
        A :class:`~tests._state_tree.StateTree` with every substate at its
        defaults.
    """
    return StateTree()


@asynccontextmanager
async def patch_get_state(tree: StateTree) -> AsyncGenerator[None, None]:
    """Make every substate's ``get_state`` resolve within *tree*.

    Args:
        tree: The substates ``get_state`` returns.

    Yields:
        Nothing; used for its side effect.
    """
    with _patch_get_state(tree):
        yield


# ---------------------------------------------------------------------------
# High-level flow helper
# ---------------------------------------------------------------------------


async def run_flow(
    tree: StateTree,
    *,
    neuron_preset: str,
    protocol_preset: str,
) -> _SimResult:
    """Drive the full preset-load → simulate → apply pipeline.

    Mirrors the user flow: load a neuron preset, load a protocol preset, build
    the neuron and protocol objects, run :func:`_compute_simulation`, and apply
    results via :meth:`~SimulationState._do_apply_simulation`.

    Args:
        tree: Fully initialized :class:`StateTree` for this test.
        neuron_preset: Name of the neuron preset to load (e.g. ``SQUID_GIANT_AXON``).
        protocol_preset: Protocol preset name (e.g. ``ACTION_POTENTIAL``).

    Returns:
        The :class:`~neuroclamp_ui.state._sweep_executor._SimResult` produced by the
        simulation, also already applied to ``tree.sim`` and ``tree.analysis``.
    """
    async with patch_get_state(tree):
        [_ async for _ in tree.neuron.load_neuron_preset(neuron_preset)]
        [_ async for _ in tree.protocol.load_protocol_preset(protocol_preset)]

    return simulate_and_apply(tree)


def simulate_and_apply(tree: StateTree) -> _SimResult:
    """Run the simulation on the already-loaded neuron/protocol state.

    Unlike :func:`run_flow`, skips preset loading so stored traces and
    any other state configured before the call are preserved.

    Args:
        tree: :class:`StateTree` with neuron and protocol already configured.

    Returns:
        The :class:`~neuroclamp_ui.state._sweep_executor._SimResult` produced by
        the simulation, also already applied to ``tree.sim`` and ``tree.analysis``.
    """
    neuron = tree.neuron._build_neuron()
    protocol = tree.protocol._build_protocol()
    mode = tree.protocol.clamp_mode
    result = _compute_simulation(
        neuron=neuron,
        protocol=protocol,
        protocols=tree.protocol._labeled_sweeps(protocol),
        mode=mode,
        stored_traces=list(tree.sim._stored_traces),
        show_hover=tree.sim.show_hover,
        min_stimulus=tree.protocol.min_stimulus,
        max_stimulus=tree.protocol.max_stimulus,
        stimulus_step=tree.protocol.stimulus_step,
        pre_stimulus_duration=tree.protocol.pre_stimulus_duration,
        stimulus_duration=tree.protocol.stimulus_duration,
        protocol_type=tree.protocol.protocol_type,
        start_frequency=tree.protocol.start_frequency,
        end_frequency=tree.protocol.end_frequency,
    )
    tree.sim._do_apply_simulation(result, tree.analysis)
    return result
