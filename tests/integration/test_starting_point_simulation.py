"""Simulations started from the resting-state starting point."""

import dataclasses

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    analyze_hyperpolarization,
    analyze_passive_properties,
    build_current_protocol,
    simulate_current_clamp,
)
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    PURKINJE,
    SIM_SAMPLING_FREQ,
    SQUID_GIANT_AXON,
    STN,
    TRN,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS
from neuroclamp.starting_point import starting_state


def _run_from_rest(neuron: Neuron, duration_ms: float) -> np.ndarray:
    """Run *neuron* from its starting state with no injected current.

    Args:
        neuron: The neuron to simulate.
        duration_ms: Run length in ms.

    Returns:
        The membrane voltage trace in mV.
    """
    n = round(duration_ms * SIM_SAMPLING_FREQ / 1000.0)
    return simulate_current_clamp(
        neuron, np.zeros(n), initial_state=starting_state(neuron)
    )["voltage"]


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
    voltage = _run_from_rest(neuron, 100.0)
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
    voltage = _run_from_rest(neuron, 200.0)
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
    neuron = NEURON_PRESETS[preset_name]()
    assert _count_spikes(_run_from_rest(neuron, 1000.0)) >= 2


def _held_run(preset_name: str, hold: float, step: float) -> ClampRun:
    """Run a family of two hyperpolarizing steps from a held resting state.

    Args:
        preset_name: Name of a neuron preset.
        hold: Holding current in µA/cm².
        step: Amplitude of the weaker step in µA/cm²; the other is double it.

    Returns:
        The run, with a 50 ms lead-in and 300 ms steps.
    """
    protocol = build_current_protocol(
        "Step",
        pre_stimulus_duration=50.0,
        stimulus_duration=300.0,
        post_stimulus_duration=100.0,
        min_stimulus=2.0 * step,
        max_stimulus=step,
        stimulus_step=abs(step),
        holding_current=hold,
    )
    neuron = NEURON_PRESETS[preset_name]()
    results = simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=starting_state(neuron, hold)
    )
    return ClampRun(neuron=neuron, protocol=protocol, results=results)


@pytest.mark.parametrize(("preset_name", "hold"), [(STN, -2.0), (PURKINJE, -3.0)])
def test_held_pacemaker_is_settled_and_shows_sag(preset_name: str, hold: float) -> None:
    """A held pacemaker is flat before the step, so its sag can be measured.

    Args:
        preset_name: Name of a pacemaking neuron preset.
        hold: Holding current in µA/cm² that silences it.
    """
    run = _held_run(preset_name, hold, -2.0)
    before = run.protocol.time_ms < run.protocol.stimulus_window_ms[0]
    assert np.ptp(run.results["voltage"][:, before]) < 1e-3
    result = analyze_hyperpolarization(run)
    assert not result.fires_spontaneously
    assert result.current_steps == pytest.approx([-4.0, -2.0])
    for ratio in result.sag_ratios:
        assert ratio is not None
        assert 0.4 < ratio < 0.9


def test_input_resistance_under_a_hold_uses_the_step_amplitude() -> None:
    """A small hold leaves the squid axon's input resistance nearly unchanged.

    Dividing by the total current instead would make it about a third.
    """
    resistances = [
        analyze_passive_properties(
            _held_run(SQUID_GIANT_AXON, hold, -0.25)
        ).properties.input_resistance
        for hold in (0.0, -0.5)
    ]
    assert resistances[1] == pytest.approx(resistances[0], rel=0.25)


def test_strongly_held_cell_is_settled_below_minus_100_mv() -> None:
    """A TRN neuron held at -3 µA/cm² is flat before the step, near -106 mV."""
    run = _held_run(TRN, -3.0, -0.5)
    before = run.protocol.time_ms < run.protocol.stimulus_window_ms[0]
    voltage = run.results["voltage"][:, before]
    assert np.ptp(voltage) < 1e-3
    assert voltage[0, 0] < -100.0


def test_cell_that_fires_under_a_depolarizing_hold_is_not_started_silent() -> None:
    """A cortical cell held at 6 µA/cm² fires before the step, as it does from rest."""
    result = analyze_hyperpolarization(_held_run(CORTICAL_PYRAMIDAL, 6.0, -0.5))
    assert result.fires_spontaneously
