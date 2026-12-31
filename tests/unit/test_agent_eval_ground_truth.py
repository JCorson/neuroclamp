"""Tests for the neurons that the agent eval measurements run on."""

import pytest

from neuroclamp.constants import FAST_SPIKING_INTERNEURON
from tests.agent_evals._ground_truth import conductance, preset_neuron


def test_preset_neuron_applies_changes() -> None:
    """Conductances and fields change; everything else stays."""
    neuron = preset_neuron(FAST_SPIKING_INTERNEURON, K_out=3.0, g_KL=0.5)
    original = preset_neuron(FAST_SPIKING_INTERNEURON)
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
        preset_neuron(FAST_SPIKING_INTERNEURON, g_Kleak=0.5)
    with pytest.raises(KeyError, match="Kleak"):
        conductance(FAST_SPIKING_INTERNEURON, "Kleak")
