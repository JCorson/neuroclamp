"""Tests that a protocol record's time axis matches the simulated one."""

import numpy as np

from neuroclamp import Neuron, build_current_protocol, simulate_current_clamp


def test_time_axis_matches_simulation_off_grid(hh_model: Neuron) -> None:
    """The protocol's time axis matches the simulated one for an off-grid duration."""
    protocol = build_current_protocol(
        "Step",
        pre_stimulus_duration=2.3,
        stimulus_duration=1.1,
        post_stimulus_duration=1.3,
    )
    result = simulate_current_clamp(hh_model, protocol.stimulus)
    np.testing.assert_allclose(result[0]["time"], protocol.time_ms)
