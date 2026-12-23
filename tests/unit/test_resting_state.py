"""Tests for where a current-clamp run starts (no simulation runs)."""

import dataclasses
import logging
import math

import pytest

from neuroclamp import find_resting_equilibrium
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    PURKINJE,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS
from neuroclamp.resting_state import find_starting_point, start_at_rest

_QUIESCENT = [
    SQUID_GIANT_AXON,
    FAST_SPIKING_INTERNEURON,
    CORTICAL_PYRAMIDAL,
    THALAMIC_RELAY,
    CA1_PYRAMIDAL,
]
_SPONTANEOUS = [PURKINJE, STN, TRN, DOPAMINERGIC]


@pytest.mark.parametrize("preset_name", _QUIESCENT)
def test_quiescent_preset_starts_at_its_resting_equilibrium(preset_name: str) -> None:
    """A cell with a stable rest starts at its zero-current (V, Ca²⁺) point.

    Args:
        preset_name: Name of a quiescent neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    eq = find_resting_equilibrium(neuron)
    started = start_at_rest(neuron)
    assert started.v_rest == pytest.approx(eq.v, abs=1e-6)
    if neuron.calcium_dynamics is not None:
        assert started.calcium_dynamics is not None
        assert started.calcium_dynamics.ca_init == pytest.approx(eq.ca_i)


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
    with caplog.at_level(logging.DEBUG, logger="neuroclamp.resting_state"):
        first = start_at_rest(neuron)
        second = start_at_rest(neuron)
    assert first.v_rest == second.v_rest == neuron.v_rest
    records = [r for r in caplog.records if r.name == "neuroclamp.resting_state"]
    assert len(records) == 1
    assert "No zero-current potential" in records[0].getMessage()


def test_starting_point_reports_unstable_zero_current_potential() -> None:
    """For a pacemaker, the zero-current potential is reported as unstable."""
    point = find_starting_point(NEURON_PRESETS[PURKINJE]())
    assert point.zero_current_v is not None
    assert point.zero_current_v == pytest.approx(-40.6, abs=0.1)
    assert not point.stable


def test_starting_point_reports_snc_zero_current_potential() -> None:
    """The SNc cell's zero-current potential is found and reported unstable."""
    point = find_starting_point(NEURON_PRESETS[DOPAMINERGIC]())
    assert point.zero_current_v is not None
    assert point.zero_current_v == pytest.approx(-67.45, abs=0.1)
    assert not point.stable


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


def test_bistable_cell_starts_at_its_stable_rest() -> None:
    """With several zero-current points, the run starts at the stable one.

    At K_out = 4 mM, the cortical pyramidal cell rests near −68.6 mV and has
    unstable zero-current points nearer −20 mV, where a search that returns a
    single root lands.
    """
    neuron = dataclasses.replace(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), K_out=4.0)
    point = find_starting_point(neuron)
    assert point.stable
    assert point.v == pytest.approx(-68.57, abs=0.01)
    assert point.zero_current_v == point.v


def test_bistable_calcium_cell_starts_at_its_stable_rest() -> None:
    """A cell with Ca²⁺ dynamics also starts at its stable rest, with its Ca²⁺.

    Doubling the STN cell's K⁺ leak gives it a stable rest near −67.6 mV
    below two unstable zero-current points.
    """
    neuron = _stn_with_doubled_k_leak()
    started = start_at_rest(neuron)
    assert started.v_rest == pytest.approx(-67.58, abs=0.01)
    eq = find_resting_equilibrium(neuron)
    assert started.calcium_dynamics is not None
    assert started.calcium_dynamics.ca_init == pytest.approx(eq.ca_i)


def test_stn_reports_the_zero_current_potential_nearest_its_preset_voltage() -> None:
    """With no stable point, the unstable one nearest ``v_rest`` is reported."""
    point = find_starting_point(NEURON_PRESETS[STN]())
    assert not point.stable
    assert point.zero_current_v == pytest.approx(-60.38, abs=0.01)
    assert point.v == NEURON_PRESETS[STN]().v_rest


def test_a_hold_gives_a_pacemaker_a_resting_state() -> None:
    """Held at -2 µA/cm², the STN neuron starts settled below its preset voltage."""
    neuron = NEURON_PRESETS[STN]()
    point = find_starting_point(neuron, -2.0)
    assert point.stable
    assert point.v == pytest.approx(-69.1, abs=0.5)

    started = start_at_rest(neuron, -2.0)
    assert started.v_rest == point.v
    assert started.calcium_dynamics is not None
    assert started.calcium_dynamics.ca_init == point.ca_i


def test_a_hold_too_weak_to_silence_a_pacemaker_keeps_its_preset_voltage() -> None:
    """At -1 µA/cm² the STN neuron still fires, so it has no resting state."""
    neuron = NEURON_PRESETS[STN]()
    assert not find_starting_point(neuron, -1.0).stable
    assert start_at_rest(neuron, -1.0).v_rest == neuron.v_rest


def test_a_hold_does_not_change_the_start_without_one() -> None:
    """The cached starting point of a held neuron is separate from its rest."""
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    held = find_starting_point(neuron, -2.0)
    assert held.v < find_starting_point(neuron).v


@pytest.mark.parametrize(
    ("preset_name", "hold", "expected"),
    [(TRN, -3.0, -105.8), (CA1_PYRAMIDAL, -7.0, -107.6)],
)
def test_a_strong_hold_starts_below_the_unheld_search_range(
    preset_name: str, hold: float, expected: float
) -> None:
    """A strong hyperpolarizing hold settles the cell below -100 mV.

    Args:
        preset_name: Name of a neuron preset.
        hold: Holding current in µA/cm².
        expected: Resting potential under that current in mV.
    """
    point = find_starting_point(NEURON_PRESETS[preset_name](), hold)
    assert point.stable
    assert point.v == pytest.approx(expected, abs=0.2)


def test_a_depolarizing_hold_does_not_start_in_depolarization_block() -> None:
    """A cell that fires under the hold starts from its preset voltage.

    At 6 µA/cm² the cortical cell's only stable voltage is a block near -25 mV,
    which it does not reach from rest.
    """
    neuron = NEURON_PRESETS[CORTICAL_PYRAMIDAL]()
    assert find_resting_equilibrium(neuron, holding_current=6.0).stable
    assert not find_starting_point(neuron, 6.0).stable
    assert start_at_rest(neuron, 6.0).v_rest == neuron.v_rest


def test_a_subthreshold_depolarizing_hold_starts_settled() -> None:
    """A cell that a weak depolarizing hold leaves silent starts at its held rest."""
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    point = find_starting_point(neuron, 4.0)
    assert point.stable
    assert point.v == pytest.approx(-62.3, abs=0.1)


@pytest.mark.parametrize("hold", [math.nan, math.inf, -math.inf])
def test_a_non_finite_hold_is_rejected(hold: float) -> None:
    """A hold that is not a finite number is an error, not a missing rest.

    Args:
        hold: A non-finite holding current.
    """
    with pytest.raises(ValueError, match="must be finite"):
        find_starting_point(NEURON_PRESETS[STN](), hold)
