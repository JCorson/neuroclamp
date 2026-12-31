"""E2E tests for the continuous loop: its pacing, and when it ends."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import httpx2
import pytest
import reflex as rx
from reflex.utils.token_manager import LocalTokenManager

from neuroclamp.constants import ACTION_POTENTIAL, SQUID_GIANT_AXON
from neuroclamp_ui.api import traces
from neuroclamp_ui.state import SimulationState, simulation
from tests.e2e.conftest import BackgroundSelf, StateTree, patch_get_state

#: Limit on any single step, so that a loop that hangs fails its test.
_STEP_LIMIT_S = 20.0


@pytest.fixture()
def connections(monkeypatch: pytest.MonkeyPatch) -> LocalTokenManager:
    """Give the app a token manager with no connected page.

    Args:
        monkeypatch: Pytest's patching fixture.

    Returns:
        The token manager that the loop asks.
    """
    manager = LocalTokenManager()
    monkeypatch.setattr(rx, "get_token_manager", lambda: manager)
    return manager


@pytest.fixture()
async def tree(state_tree: StateTree) -> AsyncGenerator[StateTree, None]:
    """Provide a state tree set up for a short run, with the figure store empty.

    Args:
        state_tree: The fresh state tree.

    Yields:
        The state tree, which every handler resolves its substates in.
    """
    traces._STORE.clear()
    async with patch_get_state(state_tree):
        [_ async for _ in state_tree.neuron.load_neuron_preset(SQUID_GIANT_AXON)]
        [_ async for _ in state_tree.protocol.load_protocol_preset(ACTION_POTENTIAL)]
        yield state_tree


def _start(tree: StateTree) -> AsyncGenerator[Any, None]:
    """Click Continuous and return the loop it starts.

    Args:
        tree: State tree to run in.

    Returns:
        The running handler; each ``anext`` gives its next browser event.
    """
    assert tree.sim.toggle_continuous_mode() is SimulationState.run_continuous
    return SimulationState.run_continuous.fn(BackgroundSelf(tree.sim))


async def _step(loop: AsyncGenerator[Any, None]) -> Any:
    """Run the loop to its next browser event.

    Args:
        loop: The running handler.

    Returns:
        The event.
    """
    return await asyncio.wait_for(anext(loop), _STEP_LIMIT_S)


async def _finish(loop: AsyncGenerator[Any, None]) -> list[Any]:
    """Run the loop to its end.

    Args:
        loop: The running handler.

    Returns:
        The events it still gave.
    """
    async with asyncio.timeout(_STEP_LIMIT_S):
        return [event async for event in loop]


async def _fetch(token: str) -> int:
    """Request a figure as the browser does.

    Args:
        token: The figure's token.

    Returns:
        The HTTP status.
    """
    transport = httpx2.ASGITransport(traces.starlette_app)
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        return (await client.get(f"/api/figure/{token}")).status_code


async def test_loop_waits_for_the_browser_to_fetch_each_figure(tree: StateTree) -> None:
    """The next figure is made only after the current one is requested."""
    loop = _start(tree)
    await _step(loop)
    first = tree.sim.sim_token
    following = asyncio.create_task(_step(loop))
    _, pending = await asyncio.wait({following}, timeout=0.3)
    assert pending
    assert tree.sim.sim_token == first

    assert await _fetch(first) == 200
    await following
    second = tree.sim.sim_token
    assert second != first

    tree.sim.toggle_continuous_mode()
    assert await _fetch(second) == 200
    await _finish(loop)
    assert not tree.sim.continuous_loop_running


async def test_loop_goes_on_after_a_lost_fetch_while_connected(
    tree: StateTree,
    connections: LocalTokenManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A figure that is never requested does not end a connected page's loop."""
    monkeypatch.setattr(simulation, "_FETCH_TIMEOUT_S", 0.05)
    await connections.link_token_to_sid(tree.sim.router.session.client_token, "sid")
    loop = _start(tree)
    await _step(loop)
    first = tree.sim.sim_token
    await _step(loop)
    assert tree.sim.sim_token != first
    assert tree.sim.continuous_active
    tree.sim.toggle_continuous_mode()
    await _finish(loop)


async def test_loop_ends_when_its_page_is_gone(
    tree: StateTree,
    connections: LocalTokenManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing the page ends the loop and clears its flags."""
    monkeypatch.setattr(simulation, "_FETCH_TIMEOUT_S", 0.05)
    client_token = tree.sim.router.session.client_token
    await connections.link_token_to_sid(client_token, "sid")
    loop = _start(tree)
    await _step(loop)
    last = tree.sim.sim_token
    await connections.disconnect_token(client_token, "sid")
    await _finish(loop)
    assert tree.sim.sim_token == last
    assert not tree.sim.continuous_mode
    assert not tree.sim.continuous_loop_running


async def test_page_load_ends_the_loop(tree: StateTree) -> None:
    """A reloaded page is idle at once, and the old loop sends it nothing."""
    loop = _start(tree)
    await _step(loop)
    token = tree.sim.sim_token
    [_ async for _ in tree.sim.initialize_defaults()]
    assert not tree.sim.continuous_mode
    assert not tree.sim.continuous_loop_running

    await _fetch(token)
    assert await _finish(loop) == []
    assert tree.sim.sim_token == token


async def test_replaced_loop_leaves_the_new_one_running(tree: StateTree) -> None:
    """Stop and Continuous in quick succession leave one loop, the new one."""
    old = _start(tree)
    await _step(old)
    old_token = tree.sim.sim_token
    tree.sim.toggle_continuous_mode()
    new = _start(tree)
    await _step(new)
    new_token = tree.sim.sim_token

    await _fetch(old_token)
    assert await _finish(old) == []
    assert tree.sim.continuous_active
    assert tree.sim.sim_token == new_token

    await _fetch(new_token)
    await _step(new)
    assert tree.sim.sim_token != new_token
    tree.sim.toggle_continuous_mode()
    await _fetch(tree.sim.sim_token)
    await _finish(new)


async def test_continuous_leaves_other_sessions_figures(tree: StateTree) -> None:
    """Another page's figure can still be fetched after many iterations."""
    traces.put("other", {"data": [], "layout": {}}, session="another page")
    loop = _start(tree)
    for _ in range(3 * traces._MAX_PER_SESSION):
        await _step(loop)
        assert await _fetch(tree.sim.sim_token) == 200
    assert await _fetch("other") == 200
    tree.sim.toggle_continuous_mode()
    await _finish(loop)
