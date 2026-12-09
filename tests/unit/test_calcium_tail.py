"""Unit tests for the calcium decay tails added to protocol presets."""

import pytest

from neuroclamp.constants import (
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    STEADY_STATE_INACTIVATION,
)
from neuroclamp.presets import NEURON_PRESETS, NEURON_PROTOCOL_ADJUSTMENTS
from neuroclamp.presets._calcium_tail import with_calcium_decay_tails


def test_with_calcium_decay_tails_sets_tail_and_keeps_other_parameters():
    """Listed protocols get a 2·tau_ca tail; other parameters and protocols stay."""
    adjustments = {"A": {"min_stimulus": 1.0}, "B": {"max_stimulus": 2.0}}
    merged = with_calcium_decay_tails(adjustments, tau_ca_ms=30.0, protocols=("A", "C"))

    assert merged["A"] == {"min_stimulus": 1.0, "post_stimulus_duration": 60.0}
    assert merged["B"] == {"max_stimulus": 2.0}
    assert merged["C"] == {"post_stimulus_duration": 60.0}
    assert adjustments == {"A": {"min_stimulus": 1.0}, "B": {"max_stimulus": 2.0}}


@pytest.mark.parametrize(
    "protocol", [IV_CURVE, NA_CHANNEL_ACTIVATION, STEADY_STATE_INACTIVATION]
)
def test_calcium_presets_voltage_clamp_tails_cover_two_tau_ca(protocol: str):
    """Every calcium preset's voltage-clamp protocols end two tau_ca after the step.

    Args:
        protocol: Voltage-clamp protocol preset name.
    """
    for name, factory in NEURON_PRESETS.items():
        calcium_dynamics = factory().calcium_dynamics
        if calcium_dynamics is None:
            continue
        tail = NEURON_PROTOCOL_ADJUSTMENTS[name][protocol]["post_stimulus_duration"]
        assert tail == pytest.approx(2.0 * calcium_dynamics.tau_ca)
