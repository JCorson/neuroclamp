"""Tests for the equilibrium module."""

import warnings
from dataclasses import replace

import pytest

from neuroclamp import (
    find_coupled_equilibrium,
    find_zero_current_voltage,
    is_stable_equilibrium,
)
from neuroclamp.channels import GatingVariable, IonChannel, IonSpecies, NernstSpec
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
from neuroclamp.equilibrium import _total_ionic_current
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESET_NAMES, NEURON_PRESETS
from neuroclamp.rates import Sigmoid


def test_total_ionic_current_type(hh_model: Neuron) -> None:
    """_total_ionic_current returns a float."""
    result = _total_ionic_current(hh_model, -65.0, 0.0)
    assert isinstance(result, float)


def test_find_zero_current_voltage_default_neuron(hh_model: Neuron) -> None:
    """Default Neuron() has a zero-current equilibrium within the search range."""
    v_eq = find_zero_current_voltage(hh_model)
    assert -100.0 < v_eq < -20.0


def test_find_zero_current_voltage_near_zero_current(hh_model: Neuron) -> None:
    """Total ionic current is near zero at the computed equilibrium voltage."""
    v_eq = find_zero_current_voltage(hh_model)
    ca_i = 0.0
    i_total = _total_ionic_current(hh_model, v_eq, ca_i)
    assert abs(i_total) < 1e-4


def test_find_zero_current_voltage_invalid_range() -> None:
    """ValueError is raised when v_min >= v_max."""
    neuron = Neuron()
    with pytest.raises(ValueError, match="v_min"):
        find_zero_current_voltage(neuron, v_min=-50.0, v_max=-80.0)


def test_find_zero_current_voltage_no_bracket() -> None:
    """ValueError is raised when the range does not bracket a root."""
    from neuroclamp.presets import make_squid_giant_axon

    # Squid HH52 rest is near −65 mV; [−100, −95] is well below any root.
    neuron = make_squid_giant_axon()
    with pytest.raises(ValueError, match="do not bracket a root"):
        find_zero_current_voltage(neuron, v_min=-100.0, v_max=-95.0)


# TRN is excluded: Huguenard & Prince kinetics (VT=−67 mV) + ICaT window
# current create an I_total(V) profile that approaches zero near −80 mV but
# without a sign change detectable by Brent's method in the default search
# range (−100 to −20 mV).  The only clear sign change in [−100, −20] is the
# Na/K balance at −37 mV, not the physiological rest at −80 mV.
# The resting potential is maintained dynamically (ICaT window current balanced
# by mixed Na⁺/K⁺ leak), but does not manifest as a Brent-findable zero
# crossing in the default search range.  See test_all_presets_stable_at_rest
# in test_current_clamp.py for the 50 ms stability verification.
#
# PURKINJE is excluded: with Ih added the cell is an autonomous oscillator
# with NO stable zero-current equilibrium anywhere in the physiological range.
# Ih (half-activation ≈ −82 mV) provides a large inward current at all
# subthreshold voltages, so I_total has no sign change.  v_rest = −65 mV is
# the simulation starting point (near the INaP threshold), not an equilibrium.
# See test_fires_spontaneously in tests/integration/test_purkinje.py.
#
# DOPAMINERGIC is excluded: it is a pacemaker, so its v_rest of −67.5 mV sits at
# an unstable zero-current point rather than a resting equilibrium.  That
# point is covered by test_dopaminergic_zero_current_point below.
#
# CORTICAL_PYRAMIDAL is excluded: after the #311 fix replaced the Pospischil
# delayed rectifier with the slow Mainen-Sejnowski Kv (closed at rest, opens
# only above ~0 mV) as the sole K conductance, the cell has no active outward
# current at depolarized voltages.  Pospischil Na's window current drives
# I_total(V=-20 mV) negative, so the default bracket [-100, -20] no longer
# spans a sign change at the resting equilibrium near -70 mV (additional
# zero crossings appear between -65 and -50 mV).  The cell rests stably at
# -70 mV in simulation, verified by test_no_spontaneous_firing in
# tests/integration/test_cortical_pyramidal.py and test_all_presets_stable_at_rest.
#
# STN is excluded post-#305: the autonomous-pacemaker preset uses INaP and Ih
# to destabilize rest near −60 mV, and the Mainen-Sejnowski Kv replaces the
# Otsuka K factory as the sole delayed rectifier (closed at rest).  I_total
# has no Brent-findable root in the default [−100, −20] mV bracket — the cell
# fires spontaneously from v_rest = −60 mV.  See test_stn_spontaneous_pacemaking
# in tests/integration/test_stn.py and test_all_presets_stable_at_rest.
_EQUILIBRIUM_PRESET_NAMES = [
    p
    for p in NEURON_PRESET_NAMES
    if p not in (TRN, PURKINJE, DOPAMINERGIC, CORTICAL_PYRAMIDAL, STN)
]


@pytest.mark.parametrize("preset_name", _EQUILIBRIUM_PRESET_NAMES)
def test_find_zero_current_voltage_all_presets(preset_name: str) -> None:
    """Every non-TRN, non-Purkinje preset has a coupled equilibrium near v_rest.

    Uses :func:`find_coupled_equilibrium` so that Ca²⁺-carrying presets with
    window currents at rest are tested against the dynamically-coupled (V, ca_i)
    equilibrium, which is what ``v_rest`` is calibrated to.  For non-Ca presets
    the coupled and static equilibria are identical.

    The declared v_rest should equal the computed equilibrium within 0.5 mV.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, _ = find_coupled_equilibrium(neuron)
    assert abs(v_eq - neuron.v_rest) < 0.5, (
        f"{preset_name}: computed equilibrium {v_eq:.4f} mV differs from "
        f"v_rest={neuron.v_rest:.4f} mV by {abs(v_eq - neuron.v_rest):.4f} mV"
    )


def test_find_coupled_equilibrium_warns_on_non_convergence() -> None:
    """RuntimeWarning is emitted when max_iter elapses without convergence.

    One root-search iteration cannot reach the default voltage tolerance.
    """
    neuron = NEURON_PRESETS[THALAMIC_RELAY]()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        v_eq, ca_i_eq = find_coupled_equilibrium(neuron, max_iter=1)
    assert isinstance(v_eq, float)
    assert ca_i_eq > 0.0


def test_find_coupled_equilibrium_no_warning_on_convergence() -> None:
    """No warning is emitted when iteration converges within max_iter."""
    neuron = NEURON_PRESETS[THALAMIC_RELAY]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        find_coupled_equilibrium(neuron)


def _calcium_channel_neuron_without_dynamics() -> Neuron:
    """Build a neuron whose resting potential depends strongly on E_Ca.

    A low-threshold Ca²⁺ conductance against a K⁺ leak, with no Ca²⁺
    dynamics, so Ca²⁺ is held at ``Ca_in``.

    Returns:
        The neuron.
    """
    gate = GatingVariable(
        name="d",
        power=2,
        alpha=Sigmoid(1.0, -80.0, 5.0),
        beta=Sigmoid(1.0, -80.0, -5.0),
    )
    return Neuron(
        channels=(
            IonChannel(
                name="CaT",
                g_max=0.2,
                gating_variables=(gate,),
                reversal_spec=NernstSpec(IonSpecies.CALCIUM),
                carries_calcium=True,
            ),
            IonChannel(
                name="L",
                g_max=1.0,
                gating_variables=(),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            ),
        )
    )


def test_find_zero_current_voltage_defaults_to_ca_in_without_dynamics() -> None:
    """Without Ca²⁺ dynamics the default Ca²⁺ is ``Ca_in``, as in simulations."""
    neuron = _calcium_channel_neuron_without_dynamics()
    assert find_zero_current_voltage(neuron) == pytest.approx(
        find_zero_current_voltage(neuron, ca_i=neuron.Ca_in), abs=1e-9
    )


def test_find_coupled_equilibrium_holds_ca_in_without_dynamics() -> None:
    """Without Ca²⁺ dynamics the equilibrium Ca²⁺ is ``Ca_in``."""
    neuron = _calcium_channel_neuron_without_dynamics()
    v_eq, ca_i_eq = find_coupled_equilibrium(neuron)
    assert ca_i_eq == neuron.Ca_in
    assert v_eq == pytest.approx(
        find_zero_current_voltage(neuron, ca_i=neuron.Ca_in), abs=1e-9
    )


_RESTING_PRESET_NAMES = [
    SQUID_GIANT_AXON,
    FAST_SPIKING_INTERNEURON,
    CORTICAL_PYRAMIDAL,
    THALAMIC_RELAY,
    CA1_PYRAMIDAL,
]
_PACEMAKER_PRESET_NAMES = [PURKINJE, STN, TRN, DOPAMINERGIC]


@pytest.mark.parametrize("preset_name", _RESTING_PRESET_NAMES)
def test_is_stable_equilibrium_true_for_quiescent_presets(preset_name: str) -> None:
    """A preset that rests quietly has a stable coupled equilibrium.

    Args:
        preset_name: Name of a quiescent neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert is_stable_equilibrium(neuron, v_eq, ca_eq)


@pytest.mark.parametrize("preset_name", _PACEMAKER_PRESET_NAMES)
def test_is_stable_equilibrium_false_for_pacemakers(preset_name: str) -> None:
    """A spontaneously firing preset's zero-current point is unstable.

    Args:
        preset_name: Name of a pacemaking neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert not is_stable_equilibrium(neuron, v_eq, ca_eq)


_CALCIUM_PRESET_NAMES = [
    p for p in NEURON_PRESET_NAMES if NEURON_PRESETS[p]().calcium_dynamics is not None
]


@pytest.mark.parametrize("preset_name", _CALCIUM_PRESET_NAMES)
def test_coupled_equilibrium_satisfies_both_conditions(preset_name: str) -> None:
    """At the returned point, the current is zero and Ca²⁺ is at rest.

    Args:
        preset_name: Name of a neuron preset with Ca²⁺ dynamics.
    """
    neuron = NEURON_PRESETS[preset_name]()
    cd = neuron.calcium_dynamics
    assert cd is not None
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    gates = {
        gv.name: gv.alpha(v_eq, ca_eq) / (gv.alpha(v_eq, ca_eq) + gv.beta(v_eq, ca_eq))
        for gv in neuron.all_gating_variables
    }
    i_ca = sum(
        ch.compute_current(v_eq, gates, neuron, ca_i=ca_eq)
        for ch in neuron.channels
        if ch.carries_calcium
    )
    assert abs(_total_ionic_current(neuron, v_eq, ca_eq)) < 1e-4
    assert ca_eq == pytest.approx(
        cd.ca_rest - cd.alpha_ca * i_ca * cd.tau_ca, abs=1e-12
    )


def test_coupled_equilibrium_finds_rest_of_a_bistable_cell() -> None:
    """A stable rest is found where Ca²⁺ and voltage depend strongly on each other.

    With little persistent Na⁺ current the SNc cell has a stable rest, held by
    SK current that turns on steeply as the voltage, and with it Ca²⁺, rises.
    """
    base = NEURON_PRESETS[DOPAMINERGIC]()
    channels = tuple(
        replace(ch, g_max=0.012) if ch.name == "NaP_SNc" else ch for ch in base.channels
    )
    neuron = replace(base, channels=channels)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert v_eq == pytest.approx(-68.93, abs=0.01)
    assert ca_eq == pytest.approx(2.160e-4, abs=1e-7)
    assert is_stable_equilibrium(neuron, v_eq, ca_eq)


def test_dopaminergic_zero_current_point() -> None:
    """The SNc preset's zero-current point sits in its subthreshold range."""
    v_eq, _ = find_coupled_equilibrium(NEURON_PRESETS[DOPAMINERGIC]())
    assert v_eq == pytest.approx(-67.45, abs=0.05)


def test_is_stable_equilibrium_follows_leak_conductance() -> None:
    """Enough K⁺ leak turns a pacemaker's zero-current point into a stable rest.

    The extra outward leak pulls the zero-current point down to where the
    Na⁺ and pacemaker currents can no longer drive the cell away from it.
    """
    base = NEURON_PRESETS[STN]()
    channels = tuple(
        replace(ch, g_max=ch.g_max * 10.0) if ch.name == "KL" else ch
        for ch in base.channels
    )
    neuron = replace(base, channels=channels)
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert is_stable_equilibrium(neuron, v_eq, ca_eq)


def test_is_stable_equilibrium_accepts_zero_calcium() -> None:
    """A Ca²⁺ concentration of zero still gives a finite Jacobian and a verdict."""
    neuron = NEURON_PRESETS[CA1_PYRAMIDAL]()
    assert neuron.calcium_dynamics is not None
    assert isinstance(is_stable_equilibrium(neuron, -65.0, 0.0), bool)
