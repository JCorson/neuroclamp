"""E2E tests for stored-trace and reset interactions.

Exercises the wiring between run → store_trace → run again → clear_stored_traces.
"""

import json

from neuroclamp.constants import ACTION_POTENTIAL, IV_CURVE, SQUID_GIANT_AXON
from neuroclamp_ui.api import traces
from tests.e2e.conftest import StateTree, run_flow, simulate_and_apply


async def test_do_store_trace_after_run(state_tree: StateTree) -> None:
    """Calling _do_store_trace after a run moves the current sweep to stored_traces."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    assert state_tree.sim.has_result

    state_tree.sim._do_store_trace()

    assert len(state_tree.sim._stored_traces) == 1


async def test_current_sweeps_survive_store(state_tree: StateTree) -> None:
    """_do_store_trace copies the sweep — it does not remove it from _current_sweeps."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )

    state_tree.sim._do_store_trace()

    assert len(state_tree.sim._current_sweeps) == 1
    assert len(state_tree.sim._stored_traces) == 1


async def test_second_run_does_not_affect_stored_traces(state_tree: StateTree) -> None:
    """A second run without reloading presets leaves stored_traces untouched."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    state_tree.sim._do_store_trace()
    stored_label = state_tree.sim._stored_traces[0].label

    # Run again without reloading presets (which would clear stored traces).
    simulate_and_apply(state_tree)

    assert len(state_tree.sim._stored_traces) == 1
    assert state_tree.sim._stored_traces[0].label == stored_label


async def test_clear_stored_traces_empties_stored_only(state_tree: StateTree) -> None:
    """_do_clear_stored_traces removes stored traces, leaving _current_sweeps intact."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    state_tree.sim._do_store_trace()
    assert len(state_tree.sim._stored_traces) == 1
    assert len(state_tree.sim._current_sweeps) == 1

    state_tree.sim._do_clear_stored_traces()

    assert state_tree.sim._stored_traces == []
    assert len(state_tree.sim._current_sweeps) == 1


async def test_store_trace_requires_prior_run(state_tree: StateTree) -> None:
    """_do_store_trace is a no-op when no simulation has been run."""
    assert not state_tree.sim.has_result

    state_tree.sim._do_store_trace()

    assert state_tree.sim._stored_traces == []


async def test_multiple_stores_accumulate(state_tree: StateTree) -> None:
    """Calling _do_store_trace twice after two runs accumulates two stored traces."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    state_tree.sim._do_store_trace()

    # Re-run without reloading presets so stored_traces are not cleared.
    simulate_and_apply(state_tree)
    state_tree.sim._do_store_trace()

    assert len(state_tree.sim._stored_traces) == 2


async def test_store_trace_sends_only_the_new_stored_trace(
    state_tree: StateTree,
) -> None:
    """store_trace stores a payload of just the new stored trace, not a figure.

    The plotted figure stays the one fetched for the run, so ``sim_token``
    is unchanged, and the new payload holds the stored sweep's response and
    stimulus traces and no layout.
    """
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    sim_token = state_tree.sim.sim_token
    before = set(traces._STORE)

    event = state_tree.sim.store_trace()

    assert event is not None
    assert state_tree.sim.sim_token == sim_token
    new_tokens = set(traces._STORE) - before
    assert len(new_tokens) == 1
    payload = json.loads(traces.get_bytes(new_tokens.pop()))
    assert list(payload) == ["data"]
    stored = state_tree.sim._stored_traces[0]
    assert [t["name"] for t in payload["data"]] == [stored.label, stored.label]
    assert all(t["meta"] == {"sweep": -1} for t in payload["data"])


async def test_clear_stored_traces_sends_nothing(state_tree: StateTree) -> None:
    """clear_stored_traces removes traces in the browser without storing data."""
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=ACTION_POTENTIAL,
    )
    state_tree.sim.store_trace()
    sim_token = state_tree.sim.sim_token
    before = set(traces._STORE)

    event = state_tree.sim.clear_stored_traces()

    assert event is not None
    assert set(traces._STORE) == before
    assert state_tree.sim.sim_token == sim_token
    assert state_tree.sim._stored_traces == []


async def test_stored_voltage_clamp_trace_is_plotted_on_rerun(
    state_tree: StateTree,
) -> None:
    """A trace stored in Voltage Clamp is drawn in the next run's figure.

    The stored copy keeps only the traces a stored reference plots, so the
    rebuilt figure must still find its total current and command.
    """
    await run_flow(
        state_tree,
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset=IV_CURVE,
    )
    state_tree.sim._do_store_trace()
    stored = state_tree.sim._stored_traces[0]
    assert stored.total_current.size > 0

    simulate_and_apply(state_tree)

    payload = json.loads(traces.get_bytes(state_tree.sim.sim_token))
    stored_figure_traces = [
        t for t in payload["data"] if t.get("meta") == {"sweep": -1}
    ]
    assert [t["name"] for t in stored_figure_traces] == [stored.label] * 2
