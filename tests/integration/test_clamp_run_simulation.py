"""Tests that ClampRun accepts the runners' output and rejects mismatched protocols."""

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    Neuron,
    build_current_protocol,
    build_voltage_protocol,
    final_state,
    simulate_current_clamp,
    simulate_voltage_clamp,
)
from neuroclamp.constants import INACTIVATION_PROTOCOL, STEP_PROTOCOL


def test_current_clamp_family_run(hh_model: Neuron) -> None:
    """A current-step family run keeps the runner's results unchanged."""
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=1.0,
        stimulus_duration=3.0,
        post_stimulus_duration=1.0,
        min_stimulus=0.0,
        max_stimulus=20.0,
        stimulus_step=10.0,
    )
    results = simulate_current_clamp(hh_model, protocol.stimulus)
    run = ClampRun(neuron=hh_model, protocol=protocol, results=results)
    assert run.neuron is hh_model
    assert run.protocol is protocol
    assert run.initial_state is None
    np.testing.assert_array_equal(run.results, results)


def test_voltage_clamp_run_keeps_initial_state(hh_model: Neuron) -> None:
    """A voltage-clamp run started from a saved state keeps it, read-only."""
    holding = build_voltage_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=2.0,
        stimulus_duration=0.0,
        post_stimulus_duration=0.0,
        min_stimulus=-70.0,
        max_stimulus=-70.0,
    )
    state = final_state(simulate_voltage_clamp(hh_model, holding.stimulus[0]), hh_model)
    protocol = build_voltage_protocol(
        INACTIVATION_PROTOCOL,
        pre_stimulus_duration=1.0,
        stimulus_duration=2.0,
        post_stimulus_duration=2.0,
        min_stimulus=-90.0,
        max_stimulus=-30.0,
        stimulus_step=30.0,
    )
    results = simulate_voltage_clamp(hh_model, protocol.stimulus, initial_state=state)
    run = ClampRun(
        neuron=hh_model, protocol=protocol, results=results, initial_state=state
    )
    assert run.initial_state is state
    assert run.results.shape == protocol.stimulus.shape
    with pytest.raises(ValueError, match="read-only"):
        run.results["voltage"][0, 0] = 0.0


def test_single_sweep_run(hh_model: Neuron) -> None:
    """A single sweep simulated from a 1-D stimulus gives a one-row run."""
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=1.0,
        stimulus_duration=2.0,
        post_stimulus_duration=1.0,
    )
    results = simulate_current_clamp(hh_model, protocol.stimulus[0])
    assert results.ndim == 1
    run = ClampRun(neuron=hh_model, protocol=protocol, results=results)
    np.testing.assert_array_equal(run.results[0], results)


def test_protocol_at_another_sampling_frequency_is_rejected(hh_model: Neuron) -> None:
    """A protocol built at 20 kHz but simulated at the simulator's rate is rejected."""
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        sampling_frequency=20_000.0,
        pre_stimulus_duration=1.0,
        stimulus_duration=2.0,
        post_stimulus_duration=1.0,
    )
    results = simulate_current_clamp(hh_model, protocol.stimulus)
    with pytest.raises(ValueError, match="time axis"):
        ClampRun(neuron=hh_model, protocol=protocol, results=results)
