"""Tests that a protocol record's time axis is the simulated one."""

from typing import Any

import numpy as np
import pytest

from neuroclamp import (
    ClampProtocol,
    ClampRun,
    Neuron,
    build_current_protocol,
    build_voltage_protocol,
    simulate_current_clamp,
    simulate_voltage_clamp,
)
from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    INACTIVATION_PROTOCOL,
    PULSE_TRAIN_PROTOCOL,
    RAMP_PROTOCOL,
    STEP_PROTOCOL,
)

# 2.31 ms is not a whole number of 0.025 ms sampling intervals; 0.3 ms is 12
# samples but gives 11.999999999999998 intervals when divided by the interval.
_OFF_GRID = [
    {
        "pre_stimulus_duration": 2.31,
        "stimulus_duration": 1.1,
        "post_stimulus_duration": 1.3,
    },
    {
        "pre_stimulus_duration": 0.3,
        "stimulus_duration": 0.3,
        "post_stimulus_duration": 0.3,
    },
]


def _assert_time_is_protocol_time(results: np.ndarray, protocol: ClampProtocol) -> None:
    """Assert that every sweep's ``time`` field equals the protocol's time axis.

    Args:
        results: Simulation result of one or several sweeps.
        protocol: The protocol whose stimulus was simulated.
    """
    time = results["time"]
    np.testing.assert_array_equal(time, np.broadcast_to(protocol.time_ms, time.shape))


@pytest.mark.parametrize("timing", _OFF_GRID)
@pytest.mark.parametrize(
    ("protocol_type", "parameters"),
    [
        (STEP_PROTOCOL, {}),
        (PULSE_TRAIN_PROTOCOL, {"pulse_width": 0.11, "pulse_interval": 0.31}),
        (CHIRP_PROTOCOL, {}),
    ],
)
def test_current_clamp_time_axis_is_the_simulated_one(
    hh_model: Neuron,
    protocol_type: str,
    parameters: dict[str, Any],
    timing: dict[str, Any],
) -> None:
    """An off-grid current protocol's time axis equals the result's exactly."""
    protocol = build_current_protocol(protocol_type, **timing, **parameters)
    results = simulate_current_clamp(hh_model, protocol.stimulus)
    _assert_time_is_protocol_time(results, protocol)
    ClampRun(neuron=hh_model, protocol=protocol, results=results)


@pytest.mark.parametrize("timing", _OFF_GRID)
@pytest.mark.parametrize(
    ("protocol_type", "parameters"),
    [
        (STEP_PROTOCOL, {}),
        (RAMP_PROTOCOL, {"start_voltage": -90.0}),
        (
            INACTIVATION_PROTOCOL,
            {"min_stimulus": -100.0, "max_stimulus": -60.0, "stimulus_step": 20.0},
        ),
    ],
)
def test_voltage_clamp_time_axis_is_the_simulated_one(
    hh_model: Neuron,
    protocol_type: str,
    parameters: dict[str, Any],
    timing: dict[str, Any],
) -> None:
    """An off-grid voltage protocol's time axis equals the result's exactly."""
    protocol = build_voltage_protocol(protocol_type, **timing, **parameters)
    results = simulate_voltage_clamp(hh_model, protocol.stimulus)
    _assert_time_is_protocol_time(results, protocol)
    ClampRun(neuron=hh_model, protocol=protocol, results=results)
