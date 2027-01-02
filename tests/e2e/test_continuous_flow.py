"""E2E tests for the continuous loop: its pacing, and when it ends."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
import reflex as rx
from reflex.utils.token_manager import LocalTokenManager

from neuroclamp.constants import ACTION_POTENTIAL, CORTICAL_PYRAMIDAL, SQUID_GIANT_AXON
from neuroclamp_ui import presets
from neuroclamp_ui.api import exports, traces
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


async def _connect(tree: StateTree, page_id: float) -> None:
    """Run the page-load handlers, as each connection of a page does.

    Args:
        tree: State tree to run in.
        page_id: What the browser gives as the page's id.
    """
    [_ async for _ in tree.sim.handle_page_load()]
    if tree.sim.identify_page(page_id) is not None:
        [_ async for _ in tree.sim.initialize_defaults()]


async def test_choice_made_while_the_page_loads_is_kept(tree: StateTree) -> None:
    """A new page keeps what the user chose before the browser gave its id."""
    [_ async for _ in tree.sim.handle_page_load()]
    [_ async for _ in tree.neuron.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert tree.sim.identify_page(1.0) is None
    assert tree.neuron.active_neuron_type == CORTICAL_PYRAMIDAL


async def test_new_page_starts_on_the_default_presets(tree: StateTree) -> None:
    """A first connection applies the default presets."""
    [_ async for _ in tree.neuron.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    await _connect(tree, 1.0)
    assert tree.neuron.active_neuron_type == presets.DEFAULT_NEURON_PRESET


async def test_reconnect_keeps_the_loop_and_the_settings(tree: StateTree) -> None:
    """A page whose connection returns goes on with its neuron and protocol."""
    await _connect(tree, 1.0)
    [_ async for _ in tree.neuron.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    loop = _start(tree)
    await _step(loop)

    await _connect(tree, 1.0)
    assert tree.sim.continuous_active
    assert tree.neuron.active_neuron_type == CORTICAL_PYRAMIDAL
    first = tree.sim.sim_token
    await _fetch(first)
    await _step(loop)
    assert tree.sim.sim_token != first
    tree.sim.toggle_continuous_mode()
    await _fetch(tree.sim.sim_token)
    await _finish(loop)


async def test_reconnect_after_reset_keeps_the_settings(tree: StateTree) -> None:
    """Reset does not make a later reconnect look like a new page."""
    await _connect(tree, 1.0)
    [_ async for _ in tree.neuron.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    [_ async for _ in tree.sim.reset_to_defaults()]
    await _connect(tree, 1.0)
    assert tree.neuron.active_neuron_type == CORTICAL_PYRAMIDAL


async def test_reload_ends_the_loop(tree: StateTree) -> None:
    """A reloaded page is idle at once, and the old loop sends it nothing."""
    await _connect(tree, 1.0)
    loop = _start(tree)
    await _step(loop)
    token = tree.sim.sim_token
    await _connect(tree, 2.0)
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


async def test_restart_survives_the_old_loops_cleanup(tree: StateTree) -> None:
    """Continuous clicked while the old loop is ending is not turned off by it."""
    old = _start(tree)
    await _step(old)
    tree.sim.toggle_continuous_mode()
    new = _start(tree)
    await _fetch(tree.sim.sim_token)
    assert await _finish(old) == []
    await _step(new)
    assert tree.sim.continuous_active
    tree.sim.toggle_continuous_mode()
    await _fetch(tree.sim.sim_token)
    await _finish(new)


async def test_restart_stopped_before_it_starts_leaves_the_page_idle(
    tree: StateTree,
) -> None:
    """Stop, Continuous, Stop in quick succession ends with Run available."""
    old = _start(tree)
    await _step(old)
    tree.sim.toggle_continuous_mode()
    new = _start(tree)
    tree.sim.toggle_continuous_mode()
    assert await _finish(new) == []
    await _fetch(tree.sim.sim_token)
    await _finish(old)
    assert not tree.sim.continuous_mode
    assert not tree.sim.continuous_loop_running


async def test_reload_during_a_simulation_discards_its_result(
    tree: StateTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweep that finishes after the page was reloaded is not shown.

    Args:
        tree: State tree to run in.
        monkeypatch: Pytest's patching fixture.
    """
    put = traces.put

    def put_as_page_reloads(*args: Any, **kwargs: Any) -> None:
        """Store the figure, with another loop taking over at that moment.

        Args:
            *args: Arguments of ``traces.put``.
            **kwargs: Keyword arguments of ``traces.put``.
        """
        put(*args, **kwargs)
        tree.sim._cont_run_id = "another loop"

    monkeypatch.setattr(traces, "put", put_as_page_reloads)
    assert await _finish(_start(tree)) == []
    assert tree.sim._current_sweeps == []
    assert tree.sim.sim_token == ""


async def test_simulation_error_is_shown_and_ends_the_loop(
    tree: StateTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A simulation that raises shows its message and leaves the page idle."""

    def fail() -> None:
        """Raise as a rejected simulation does."""
        raise ValueError("bad stimulus")

    monkeypatch.setattr(simulation, "_continuous_run", lambda *_: fail)
    await _finish(_start(tree))
    assert tree.sim.error_message == "bad stimulus"
    assert not tree.sim.continuous_mode
    assert not tree.sim.continuous_loop_running


async def _run(tree: StateTree) -> str:
    """Click Run.

    Args:
        tree: State tree to run in.

    Returns:
        The token of the stored figure.
    """
    [_ async for _ in SimulationState.run_simulation.fn(BackgroundSelf(tree.sim))]
    return tree.sim.sim_token


async def _continuous(tree: StateTree) -> str:
    """Click Continuous and stop after one figure.

    Args:
        tree: State tree to run in.

    Returns:
        The token of the stored figure.
    """
    loop = _start(tree)
    await _step(loop)
    tree.sim.toggle_continuous_mode()
    traces._STORE[tree.sim.sim_token].fetched.set()
    await _finish(loop)
    return tree.sim.sim_token


async def _store_trace(tree: StateTree) -> str:
    """Click Store on the shown result.

    Args:
        tree: State tree to run in.

    Returns:
        The token of the stored traces.
    """
    tree.sim.store_trace()
    return list(traces._STORE)[-1]


async def _export(tree: StateTree) -> str:
    """Click Export CSV on the shown result.

    Args:
        tree: State tree to run in.

    Returns:
        The token of the stored export.
    """
    [_ async for _ in SimulationState.export_csv.fn(BackgroundSelf(tree.sim))]
    return list(exports._STORE)[-1]


@pytest.mark.parametrize("action", [_run, _continuous, _store_trace, _export])
async def test_other_pages_do_not_evict_what_a_page_stored(
    tree: StateTree,
    monkeypatch: pytest.MonkeyPatch,
    action: Callable[[StateTree], Awaitable[str]],
) -> None:
    """What one page stores outlasts any number of the same action on another.

    Args:
        tree: State tree to run in.
        monkeypatch: Pytest's patching fixture.
        action: What both pages do; returns the token it stored.
    """

    def act_as(client_token: str) -> None:
        """Let the handlers run in the session *client_token*.

        Args:
            client_token: The session's client token.
        """
        session = SimpleNamespace(client_token=client_token)
        router = SimpleNamespace(session=session)
        monkeypatch.setattr(SimulationState, "router", router)

    store = exports._STORE if action is _export else traces._STORE
    exports._STORE.clear()
    await _run(tree)
    act_as("page A")
    mine = await action(tree)
    act_as("page B")
    for _ in range(traces._MAX_PER_SESSION + 1):
        assert await action(tree) != mine
    assert mine in store
