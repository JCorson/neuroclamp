"""Integration test of spike detection for passive analysis on a simulated run.

Unit tests with synthetic traces live in tests/unit/test_passive_properties.py.
"""

import neuroclamp
from neuroclamp.analysis.passive_properties import is_subthreshold
from neuroclamp.constants import STEP_PROTOCOL


def test_is_subthreshold_rejects_spiking() -> None:
    """Suprathreshold stimulus produces spikes; is_subthreshold returns False."""
    neuron = neuroclamp.presets.make_squid_giant_axon()
    protocol = neuroclamp.build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        min_stimulus=20.0,
        max_stimulus=20.0,
    )
    result = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)[0]
    assert is_subthreshold(result["time"], result["voltage"]) is False
