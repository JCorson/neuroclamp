"""Tests for the agent's run registry (no simulation runs)."""

import pytest

from neuroclamp import Neuron, build_current_protocol
from neuroclamp.constants import CURRENT_CLAMP, STEP_PROTOCOL
from neuroclamp_agent.registry import RunRecord, RunRegistry
from neuroclamp_agent.results import RunSpec, RunSummary, to_jsonable
from tests._runs import run_with_spikes


def _record(run_id: str, samples: int = 4) -> RunRecord:
    """Build a stored one-sweep run of the given length without simulating it.

    Each sample holds 32 bytes: 8 of stimulus and 24 of results.

    Args:
        run_id: ID of the run.
        samples: Number of samples in the sweep, at least 2.

    Returns:
        The record.
    """
    spec = RunSpec(
        clamp_mode=CURRENT_CLAMP,
        neuron_preset="preset",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type=STEP_PROTOCOL,
        protocol_params={},
        blocked_channels=(),
        noise_seed=None,
        sampling_frequency=40_000.0,
        initial_voltage=-65.0,
        initial_ca_i=None,
        neuroclamp_version="0",
    )
    summary = RunSummary(run_id, 1, 0.1, (), spec, ())
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        sampling_frequency=1000.0,
        pre_stimulus_duration=0.0,
        stimulus_duration=float(samples - 1),
        post_stimulus_duration=0.0,
        min_stimulus=0.0,
        max_stimulus=0.0,
        stimulus_step=1.0,
    )
    return RunRecord(run_with_spikes(Neuron(), protocol), summary)


def test_registry_returns_stored_run_and_none_for_unknown_id() -> None:
    """A stored run is found by its ID and an unknown ID gives ``None``."""
    registry = RunRegistry()
    record = _record("a")

    registry.add(record)

    assert registry.get("a") is record
    assert registry.get("missing") is None


def test_registry_drops_oldest_run_beyond_max_runs() -> None:
    """The oldest run is dropped when the run limit is reached."""
    registry = RunRegistry(max_runs=2)

    for run_id in ("a", "b", "c"):
        registry.add(_record(run_id))

    assert registry.ids() == ("b", "c")


def test_registry_drops_oldest_runs_beyond_max_bytes() -> None:
    """Several old runs are dropped at once to fit the byte budget.

    The two small runs fit together; the large one leaves room for neither,
    and is kept although it alone is over the budget.
    """
    registry = RunRegistry(max_bytes=600)

    registry.add(_record("a", samples=8))
    registry.add(_record("b", samples=8))
    registry.add(_record("c", samples=1000))

    assert registry.ids() == ("c",)


def test_record_size_counts_stimulus_and_results() -> None:
    """A run's size is the bytes of its stimulus and of its results."""
    record = _record("a", samples=8)
    run = record.run

    assert record.nbytes == run.protocol.stimulus.nbytes + run.results.nbytes
    assert run.results.nbytes > 0


@pytest.mark.parametrize("kwargs", [{"max_runs": 0}, {"max_bytes": 0}])
def test_registry_rejects_limits_below_one(kwargs: dict[str, int]) -> None:
    """A registry that could hold nothing is rejected.

    Args:
        kwargs: Constructor arguments with a limit below 1.
    """
    with pytest.raises(ValueError):
        RunRegistry(**kwargs)


def test_new_run_ids_are_short_and_distinct() -> None:
    """Run IDs are eight characters and do not repeat."""
    registry = RunRegistry()

    ids = {registry.new_run_id() for _ in range(100)}

    assert len(ids) == 100
    assert {len(run_id) for run_id in ids} == {8}


def test_to_jsonable_turns_non_finite_values_into_null() -> None:
    """A NaN reaches a JSON result as ``None``."""
    summary = RunSummary("a", 1, float("nan"), (), _record("a").summary.spec, ())

    assert to_jsonable(summary)["duration"] is None
