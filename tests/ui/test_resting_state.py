"""Tests for where the app starts a current-clamp run."""

import dataclasses
import logging

import numpy as np
import pytest

from neuroclamp import find_coupled_equilibrium, simulate_current_clamp
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    PURKINJE,
    SIM_SAMPLING_FREQ,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS
from neuroclamp_ui.resting_state import find_starting_point, start_at_rest

_QUIESCENT = [
    SQUID_GIANT_AXON,
    FAST_SPIKING_INTERNEURON,
    CORTICAL_PYRAMIDAL,
    THALAMIC_RELAY,
    CA1_PYRAMIDAL,
]
_SPONTANEOUS = [PURKINJE, STN, TRN, DOPAMINERGIC]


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


@pytest.mark.parametrize("preset_name", _QUIESCENT)
def test_quiescent_preset_starts_at_its_coupled_equilibrium(preset_name: str) -> None:
    """A cell with a stable rest starts at its zero-current (V, Ca²⁺) point.

    Args:
        preset_name: Name of a quiescent neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    started = start_at_rest(neuron)
    assert started.v_rest == pytest.approx(v_eq, abs=1e-6)
    if neuron.calcium_dynamics is not None:
        assert started.calcium_dynamics is not None
        assert started.calcium_dynamics.ca_init == pytest.approx(ca_eq)


def test_run_without_stimulus_is_flat_after_a_concentration_change() -> None:
    """Raising K_out moves rest, and the run still starts there without drift."""
    neuron = dataclasses.replace(NEURON_PRESETS[SQUID_GIANT_AXON](), K_out=8.0)
    voltage = _run_without_stimulus(start_at_rest(neuron), 100.0)
    assert np.ptp(voltage) < 1e-3
    assert voltage[0] > -65.0  # depolarized from the preset's −65 mV rest


@pytest.mark.parametrize("preset_name", _SPONTANEOUS)
def test_spontaneously_firing_preset_keeps_its_preset_voltage(
    preset_name: str,
) -> None:
    """A cell with no stable rest starts from its preset's ``v_rest``.

    Args:
        preset_name: Name of a pacemaking neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    started = start_at_rest(neuron)
    assert started.v_rest == neuron.v_rest
    assert started.calcium_dynamics == neuron.calcium_dynamics


@pytest.mark.parametrize("preset_name", [PURKINJE, STN, DOPAMINERGIC])
def test_pacemaker_still_fires_spontaneously(preset_name: str) -> None:
    """Starting a pacemaker from its preset voltage keeps it firing.

    Started at its unstable zero-current point instead, the cell would go into
    depolarization block (or, for the dopaminergic cell, fall silent).

    Args:
        preset_name: Name of a pacemaking neuron preset.
    """
    neuron = start_at_rest(NEURON_PRESETS[preset_name]())
    assert _count_spikes(_run_without_stimulus(neuron, 1000.0)) >= 2


def test_no_zero_current_point_falls_back_and_logs_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without a zero-current point in range, the run starts at the preset voltage.

    The reason is logged once for the neuron, not on every rebuild.

    Args:
        caplog: Pytest log capture fixture.
    """
    neuron = dataclasses.replace(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), K_out=50.0)
    find_starting_point.cache_clear()
    with caplog.at_level(logging.INFO, logger="neuroclamp_ui.resting_state"):
        first = start_at_rest(neuron)
        second = start_at_rest(neuron)
    assert first.v_rest == second.v_rest == neuron.v_rest
    records = [r for r in caplog.records if r.name == "neuroclamp_ui.resting_state"]
    assert len(records) == 1
    assert "No zero-current potential" in records[0].getMessage()


def test_starting_point_reports_unstable_zero_current_potential() -> None:
    """For a pacemaker, the zero-current potential is reported as unstable."""
    point = find_starting_point(NEURON_PRESETS[PURKINJE]())
    assert point.zero_current_v is not None
    assert point.zero_current_v == pytest.approx(-40.6, abs=0.1)
    assert not point.stable
