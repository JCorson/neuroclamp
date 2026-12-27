"""Tests for the neurons that the agent eval measurements run on."""

import pytest

from tests.agent_evals._ground_truth import conductance, preset_neuron

_FAST_SPIKING = "Fast-Spiking Interneuron"


def test_preset_neuron_applies_changes() -> None:
    """Conductances and fields change; everything else stays."""
    neuron = preset_neuron(_FAST_SPIKING, K_out=3.0, g_KL=0.5)
    original = preset_neuron(_FAST_SPIKING)
    assert neuron.K_out == pytest.approx(3.0)
    changed = {
        new.name: new.g_max
        for new, old in zip(neuron.channels, original.channels, strict=True)
        if new.g_max != old.g_max
    }
    assert changed == {"KL": 0.5}


def test_preset_neuron_rejects_unknown_channel() -> None:
    """A misspelled channel is an error, not an unchanged neuron."""
    with pytest.raises(KeyError, match="Kleak"):
        preset_neuron(_FAST_SPIKING, g_Kleak=0.5)
    with pytest.raises(KeyError, match="Kleak"):
        conductance(_FAST_SPIKING, "Kleak")
