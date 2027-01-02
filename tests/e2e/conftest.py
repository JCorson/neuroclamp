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
from typing import Any

# Reflex's State.__init__ checks for PYTEST_CURRENT_TEST to permit bare
# instantiation outside a live app; set it before any state imports.
os.environ.setdefault("PYTEST_CURRENT_TEST", "conftest::e2e")

import pytest  # noqa: E402

pytest.importorskip("reflex")

from neuroclamp_ui.state._sweep_executor import (  # noqa: E402
    _compute_simulation,
    _SimResult,
)
from neuroclamp_ui.state.simulation import SimulationState  # noqa: E402
from tests._state_tree import StateTree  # noqa: E402
from tests._state_tree import patch_get_state as _patch_get_state  # noqa: E402


class BackgroundSelf:
    """Stand-in for the ``self`` of a background handler.

    Supports ``async with self`` and forwards attribute reads and writes to a
    bare state instance, so a background handler's underlying function can
    run without a live Reflex app.
    """

    def __init__(self, state: SimulationState) -> None:
        """Wrap *state*.

        Args:
            state: Bare state instance to forward to.
        """
        object.__setattr__(self, "_state", state)

    async def __aenter__(self) -> "BackgroundSelf":
        """Enter the (no-op) state lock.

        Returns:
            This stand-in.
        """
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Leave the (no-op) state lock.

        Args:
            *exc: Exception type, value, and traceback (ignored).
        """

    def __getattr__(self, name: str) -> Any:
        """Forward attribute reads to the wrapped state.

        Args:
            name: Attribute name.

        Returns:
            The wrapped state's attribute.
        """
        return getattr(self._state, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Forward attribute writes to the wrapped state.

        Args:
            name: Attribute name.
            value: Value to assign.
        """
        setattr(self._state, name, value)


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
    result = _compute_simulation(
        neuron=neuron,
        protocol=protocol,
        protocols=tree.protocol._labeled_sweeps(protocol),
        stored_traces=list(tree.sim._stored_traces),
        show_hover=tree.sim.show_hover,
        session=tree.sim.router.session.client_token,
    )
    tree.sim._do_apply_simulation(result, tree.analysis)
    return result
