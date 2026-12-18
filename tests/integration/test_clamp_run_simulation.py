"""Tests that simulate_protocol runs a protocol record as the clamp functions do."""

from typing import Any

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    Neuron,
    build_current_protocol,
    build_voltage_protocol,
    final_state,
    simulate_current_clamp,
    simulate_protocol,
    simulate_voltage_clamp,
)

SHORT: dict[str, Any] = {
    "pre_stimulus_duration": 2.0,
    "stimulus_duration": 5.0,
    "post_stimulus_duration": 2.0,
}


def test_current_step_family_matches_simulate_current_clamp(hh_model: Neuron) -> None:
    """Each sweep of a current Step family equals the direct simulation."""
    protocol = build_current_protocol(
        "Step", min_stimulus=0.0, max_stimulus=10.0, stimulus_step=5.0, **SHORT
    )
    run = simulate_protocol(hh_model, protocol)
    expected = simulate_current_clamp(hh_model, protocol.stimulus)
    assert run.n_sweeps == 3
    assert run.protocol is protocol
    assert run.neuron is hh_model
    assert run.initial_state is None
    for got, want in zip(run.results, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_inactivation_matches_simulate_voltage_clamp(hh_model: Neuron) -> None:
    """Each sweep of an Inactivation protocol equals the direct simulation."""
    protocol = build_voltage_protocol(
        "Inactivation",
        min_stimulus=-100.0,
        max_stimulus=-40.0,
        stimulus_step=30.0,
        **SHORT,
    )
    run = simulate_protocol(hh_model, protocol)
    expected = simulate_voltage_clamp(hh_model, protocol.stimulus)
    assert run.n_sweeps == protocol.n_sweeps == 3
    for got, want in zip(run.results, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_single_sweep_result_is_one_dimensional(hh_model: Neuron) -> None:
    """A single-sweep Chirp gives one result covering every stimulus sample."""
    protocol = build_current_protocol("Chirp", **SHORT)
    run = simulate_protocol(hh_model, protocol)
    assert run.n_sweeps == 1
    assert run.results[0].shape == (protocol.stimulus.shape[1],)
    np.testing.assert_allclose(run.results[0]["time"], protocol.time_ms)


def test_initial_state_is_used_and_kept(hh_model: Neuron) -> None:
    """A given initial state starts every sweep and is kept on the run."""
    warmup = simulate_current_clamp(
        hh_model, build_current_protocol("Step", **SHORT).stimulus[0]
    )
    state = final_state(warmup, hh_model)
    protocol = build_current_protocol(
        "Step", min_stimulus=0.0, max_stimulus=5.0, stimulus_step=5.0, **SHORT
    )
    run = simulate_protocol(hh_model, protocol, initial_state=state)
    expected = simulate_current_clamp(hh_model, protocol.stimulus, initial_state=state)
    assert run.initial_state is state
    for got, want in zip(run.results, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_run_rejects_result_count_mismatch(hh_model: Neuron) -> None:
    """A run must hold exactly one result per protocol sweep."""
    protocol = build_current_protocol(
        "Step", min_stimulus=0.0, max_stimulus=5.0, stimulus_step=5.0, **SHORT
    )
    run = simulate_protocol(hh_model, protocol)
    with pytest.raises(ValueError, match="1 results for a protocol of 2 sweeps"):
        ClampRun(neuron=hh_model, protocol=protocol, results=run.results[:1])


def test_results_are_read_only(hh_model: Neuron) -> None:
    """A run's traces cannot be changed in place."""
    run = simulate_protocol(hh_model, build_current_protocol("Step", **SHORT))
    with pytest.raises(ValueError, match="read-only"):
        run.results[0]["voltage"][0] = 0.0


def test_time_axis_matches_simulation_off_grid(hh_model: Neuron) -> None:
    """The protocol's time axis matches the simulated one for an off-grid duration."""
    protocol = build_current_protocol(
        "Step",
        pre_stimulus_duration=2.3,
        stimulus_duration=1.1,
        post_stimulus_duration=1.3,
    )
    run = simulate_protocol(hh_model, protocol)
    np.testing.assert_allclose(run.results[0]["time"], protocol.time_ms)
