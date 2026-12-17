"""Tests for the agent's run registry (no simulation runs)."""

import numpy as np
import pytest

from neuroclamp import Neuron
from neuroclamp_agent.registry import RunRecord, RunRegistry
from neuroclamp_agent.results import RunSpec, RunSummary, to_jsonable


def _record(run_id: str, samples: int = 4) -> RunRecord:
    """Build a stored run with a stimulus of the given length and no traces.

    Args:
        run_id: ID of the run.
        samples: Number of stimulus samples.

    Returns:
        The record.
    """
    spec = RunSpec(
        clamp_mode="Current Clamp",
        neuron_preset="preset",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type="Step",
        protocol_params={},
        blocked_channels=(),
        noise_seed=None,
        sampling_frequency_hz=40_000.0,
        initial_voltage_mv=-65.0,
        initial_ca_i_mm=None,
        neuroclamp_version="0",
    )
    summary = RunSummary(run_id, 1, 0.1, (), spec, ())
    return RunRecord(Neuron(), np.zeros((1, samples)), (), summary)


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
    """Old runs are dropped to fit the byte budget, but the newest is kept."""
    registry = RunRegistry(max_bytes=100)

    registry.add(_record("a", samples=8))
    registry.add(_record("b", samples=8))
    registry.add(_record("c", samples=1000))

    assert registry.ids() == ("c",)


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


def test_to_jsonable_rejects_non_finite_values() -> None:
    """A NaN cannot reach a JSON result."""
    summary = RunSummary("a", 1, float("nan"), (), _record("a").summary.spec, ())

    with pytest.raises(ValueError):
        to_jsonable(summary)
