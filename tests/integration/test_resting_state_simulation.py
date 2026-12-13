"""Simulations started where the app starts a current-clamp run."""

import dataclasses

import numpy as np
import pytest

from neuroclamp import simulate_current_clamp
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    PURKINJE,
    SIM_SAMPLING_FREQ,
    SQUID_GIANT_AXON,
    STN,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS
from neuroclamp_ui.resting_state import start_at_rest


def _run_without_stimulus(neuron: Neuron, duration_ms: float) -> np.ndarray:
    """Run *neuron* in current clamp with no injected current.

    Args:
        neuron: The neuron to simulate.
        duration_ms: Run length in ms.

    Returns:
        The membrane voltage trace in mV.
    """
    n = round(duration_ms * SIM_SAMPLING_FREQ / 1000.0)
    return simulate_current_clamp(neuron, np.zeros(n))["voltage"]


def _count_spikes(voltage: np.ndarray) -> int:
    """Count upward crossings of 0 mV.

    Args:
        voltage: Membrane voltage trace in mV.

    Returns:
        Number of action potentials in the trace.
    """
    above = voltage > 0.0
    return int(np.count_nonzero(above[1:] & ~above[:-1]))


def test_run_without_stimulus_is_flat_after_a_concentration_change() -> None:
    """Raising K_out moves rest, and the run still starts there without drift."""
    neuron = dataclasses.replace(NEURON_PRESETS[SQUID_GIANT_AXON](), K_out=8.0)
    voltage = _run_without_stimulus(start_at_rest(neuron), 100.0)
    assert np.ptp(voltage) < 1e-3
    assert voltage[0] > -65.0  # depolarized from the preset's −65 mV rest


def _stn_with_doubled_k_leak() -> Neuron:
    """Return the STN preset with twice its K⁺ leak conductance.

    Returns:
        The modified neuron, which has a stable rest near −67.6 mV.
    """
    base = NEURON_PRESETS[STN]()
    channels = tuple(
        dataclasses.replace(ch, g_max=ch.g_max * 2.0) if ch.name == "KL" else ch
        for ch in base.channels
    )
    return dataclasses.replace(base, channels=channels)


@pytest.mark.parametrize(
    "neuron",
    [
        dataclasses.replace(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), K_out=4.0),
        _stn_with_doubled_k_leak(),
    ],
    ids=["cortical-K_out-4", "stn-KL-x2"],
)
def test_bistable_cell_starts_flat_at_its_stable_rest(neuron: Neuron) -> None:
    """A cell with several zero-current points starts flat at its stable rest.

    Args:
        neuron: A neuron whose stable rest lies below unstable zero-current
            points.
    """
    voltage = _run_without_stimulus(start_at_rest(neuron), 200.0)
    assert _count_spikes(voltage) == 0
    assert np.ptp(voltage) < 0.1
    assert voltage[0] < -65.0


@pytest.mark.parametrize("preset_name", [PURKINJE, STN, DOPAMINERGIC])
def test_pacemaker_still_fires_spontaneously(preset_name: str) -> None:
    """Starting a pacemaker from its preset voltage keeps it firing.

    Started at its unstable zero-current point instead, the cell would go into
    depolarization block; the dopaminergic cell paces from either.

    Args:
        preset_name: Name of a pacemaking neuron preset.
    """
    neuron = start_at_rest(NEURON_PRESETS[preset_name]())
    assert _count_spikes(_run_without_stimulus(neuron, 1000.0)) >= 2
