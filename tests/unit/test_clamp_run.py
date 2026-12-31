"""Unit tests for the ClampRun record, using hand-built results."""

import dataclasses
from typing import cast

import numpy as np
import pytest

from neuroclamp import (
    ClampProtocol,
    ClampRun,
    ClampState,
    Neuron,
    SimulationResult,
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp.constants import SIM_SAMPLING_FREQ, STEP_PROTOCOL

_SIM_INTERVAL_MS = 1000.0 / SIM_SAMPLING_FREQ


def _family_protocol(
    sampling_frequency: float = SIM_SAMPLING_FREQ,
    pre_stimulus_duration: float = 1.0,
    stimulus_duration: float = 2.0,
    post_stimulus_duration: float = 1.0,
) -> ClampProtocol:
    """Build a short three-sweep current-step protocol.

    Args:
        sampling_frequency: Sampling frequency of the stimulus in Hz.
        pre_stimulus_duration: Duration before the step in ms.
        stimulus_duration: Duration of the step in ms.
        post_stimulus_duration: Duration after the step in ms.

    Returns:
        The protocol record.
    """
    return build_current_protocol(
        STEP_PROTOCOL,
        sampling_frequency=sampling_frequency,
        pre_stimulus_duration=pre_stimulus_duration,
        stimulus_duration=stimulus_duration,
        post_stimulus_duration=post_stimulus_duration,
        min_stimulus=0.0,
        max_stimulus=10.0,
        stimulus_step=5.0,
    )


def _single_protocol() -> ClampProtocol:
    """Build a short single-sweep voltage-step protocol.

    Returns:
        The protocol record.
    """
    return build_voltage_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=1.0,
        stimulus_duration=2.0,
        post_stimulus_duration=1.0,
    )


def _fake_results(
    n_sweeps: int, n_samples: int, interval_ms: float = _SIM_INTERVAL_MS
) -> SimulationResult:
    """Build a result array shaped and timed like the simulator's output.

    Args:
        n_sweeps: Number of sweeps (rows).
        n_samples: Number of samples per sweep.
        interval_ms: Sampling interval of the ``"time"`` field in ms.

    Returns:
        Structured array of shape ``(n_sweeps, n_samples)``.
    """
    dtype = [("time", "f8"), ("voltage", "f8"), ("Itotal", "f8")]
    results = np.zeros((n_sweeps, n_samples), dtype=dtype)
    results["time"] = np.linspace(0.0, (n_samples - 1) * interval_ms, n_samples)
    results["voltage"] = -65.0
    return cast("SimulationResult", results)


def _matching_results(protocol: ClampProtocol) -> SimulationResult:
    """Build results that belong to a protocol.

    Args:
        protocol: The protocol the results are for.

    Returns:
        Structured array with one row per sweep and one sample per stimulus
        sample.
    """
    return _fake_results(*protocol.stimulus.shape)


def test_run_keeps_its_parts(hh_model: Neuron) -> None:
    """A run keeps the neuron, protocol and initial state it was given."""
    protocol = _family_protocol()
    state = ClampState(V=-65.0, gating={"m": 0.05, "h": 0.6, "n": 0.3})
    run = ClampRun(
        neuron=hh_model,
        protocol=protocol,
        results=_matching_results(protocol),
        initial_state=state,
    )
    assert run.neuron is hh_model
    assert run.protocol is protocol
    assert run.initial_state is state


def test_initial_state_defaults_to_none(hh_model: Neuron) -> None:
    """A run made without an initial state records none."""
    protocol = _family_protocol()
    run = ClampRun(
        neuron=hh_model, protocol=protocol, results=_matching_results(protocol)
    )
    assert run.initial_state is None


def test_family_result_is_kept_as_given(hh_model: Neuron) -> None:
    """A 2-D family result is stored with one row per sweep and unchanged values."""
    protocol = _family_protocol()
    results = _matching_results(protocol)
    run = ClampRun(neuron=hh_model, protocol=protocol, results=results)
    assert run.results.shape == results.shape
    np.testing.assert_array_equal(run.results, results)


def test_single_sweep_result_is_stored_as_one_row(hh_model: Neuron) -> None:
    """A 1-D result for a single-sweep protocol is stored as a single row."""
    protocol = _single_protocol()
    results = _matching_results(protocol)[0]
    run = ClampRun(neuron=hh_model, protocol=protocol, results=results)
    assert run.results.shape == (1, results.shape[0])
    np.testing.assert_array_equal(run.results[0], results)


def test_results_are_read_only(hh_model: Neuron) -> None:
    """Writing to a run's results raises."""
    protocol = _family_protocol()
    run = ClampRun(
        neuron=hh_model, protocol=protocol, results=_matching_results(protocol)
    )
    with pytest.raises(ValueError, match="read-only"):
        run.results["voltage"][0, 0] = 1.0


def test_results_are_a_copy(hh_model: Neuron) -> None:
    """Writing to the caller's array afterward leaves the run unchanged."""
    protocol = _family_protocol()
    results = _matching_results(protocol)
    run = ClampRun(neuron=hh_model, protocol=protocol, results=results)
    results["voltage"][0, 0] = 1.0
    assert run.results["voltage"][0, 0] == pytest.approx(-65.0)


def test_fields_cannot_be_reassigned(hh_model: Neuron) -> None:
    """A run is frozen."""
    protocol = _family_protocol()
    run = ClampRun(
        neuron=hh_model, protocol=protocol, results=_matching_results(protocol)
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        run.results = _matching_results(protocol)  # ty: ignore[invalid-assignment]


def test_too_few_sweeps_are_rejected(hh_model: Neuron) -> None:
    """Results with fewer sweeps than the protocol are rejected."""
    protocol = _family_protocol()
    n_sweeps, n_samples = protocol.stimulus.shape
    results = _fake_results(n_sweeps - 1, n_samples)
    with pytest.raises(ValueError, match="2 result sweep"):
        ClampRun(neuron=hh_model, protocol=protocol, results=results)


def test_single_sweep_result_for_a_family_is_rejected(hh_model: Neuron) -> None:
    """A 1-D result counts as one sweep, so it does not fit a three-sweep family."""
    protocol = _family_protocol()
    results = _matching_results(protocol)[0]
    with pytest.raises(ValueError, match="1-D result counts as one sweep"):
        ClampRun(neuron=hh_model, protocol=protocol, results=results)


def test_wrong_sample_count_is_rejected(hh_model: Neuron) -> None:
    """Results with a different number of samples per sweep are rejected."""
    protocol = _family_protocol()
    n_sweeps, n_samples = protocol.stimulus.shape
    results = _fake_results(n_sweeps, n_samples + 1)
    with pytest.raises(ValueError, match="samples per sweep"):
        ClampRun(neuron=hh_model, protocol=protocol, results=results)


def test_protocol_at_another_sampling_frequency_is_rejected(hh_model: Neuron) -> None:
    """A protocol sampled at another rate than its results is rejected.

    The results have as many samples as the protocol's stimulus, so only the
    time axis tells them apart.
    """
    protocol = _family_protocol(sampling_frequency=20_000.0)
    results = _matching_results(protocol)
    with pytest.raises(ValueError, match="20000 Hz"):
        ClampRun(neuron=hh_model, protocol=protocol, results=results)


def test_time_axis_rounding_is_accepted(hh_model: Neuron) -> None:
    """Time axes that differ only by floating-point rounding are accepted."""
    protocol = _family_protocol(
        pre_stimulus_duration=2.3, stimulus_duration=1.1, post_stimulus_duration=1.3
    )
    results = _matching_results(protocol)
    results["time"] += 1e-12
    run = ClampRun(neuron=hh_model, protocol=protocol, results=results)
    assert run.results.shape == protocol.stimulus.shape


def test_plain_array_is_rejected(hh_model: Neuron) -> None:
    """An array without a time field, such as the stimulus itself, is rejected."""
    protocol = _family_protocol()
    with pytest.raises(ValueError, match="'time' field"):
        ClampRun(
            neuron=hh_model,
            protocol=protocol,
            results=protocol.stimulus,  # ty: ignore[invalid-argument-type]
        )


def test_three_dimensional_result_is_rejected(hh_model: Neuron) -> None:
    """A result with more than two dimensions is rejected."""
    protocol = _family_protocol()
    results = cast("SimulationResult", _matching_results(protocol)[np.newaxis])
    with pytest.raises(ValueError, match="1 or 2 dimensions"):
        ClampRun(neuron=hh_model, protocol=protocol, results=results)
