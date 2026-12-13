"""The intracellular Ca²⁺ a voltage-clamp run starts from.

A voltage-clamp run starts with Ca²⁺ at the level where its dynamics rest
with the voltage held at the first command voltage.  These tests check that
level against the Ca²⁺ ODE directly; no simulation runs.
"""

from dataclasses import replace

import pytest

from neuroclamp import CalciumDynamics
from neuroclamp.clamp_simulations import (
    _initialize_gating_variables,
    _voltage_clamp_initial_ca_i,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    DOPAMINERGIC,
    PURKINJE,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS

CALCIUM_PRESETS = [THALAMIC_RELAY, CA1_PYRAMIDAL, DOPAMINERGIC, STN, TRN, PURKINJE]


def _calcium_derivative(neuron: Neuron, V: float, ca_i: float) -> float:
    """Return d[Ca²⁺]/dt with V held and every gate at steady state.

    Args:
        neuron: A neuron with Ca²⁺ dynamics.
        V: Membrane voltage in mV.
        ca_i: Intracellular Ca²⁺ concentration in mM.

    Returns:
        The rate of change of Ca²⁺ in mM/ms.
    """
    cd = neuron.calcium_dynamics
    assert cd is not None
    gating_state = _initialize_gating_variables(neuron, V, ca_i)
    i_ca = sum(
        ch.compute_current(V, gating_state, neuron, ca_i=ca_i)
        for ch in neuron.channels
        if ch.carries_calcium
    )
    return cd.derivative(i_ca, ca_i)


def test_without_calcium_dynamics_starts_at_ca_in(hh_model: Neuron) -> None:
    """Without Ca²⁺ dynamics, Ca²⁺ is held at the neuron's ``Ca_in``.

    Args:
        hh_model: The squid giant axon neuron.
    """
    assert _voltage_clamp_initial_ca_i(hh_model, -70.0) == hh_model.Ca_in


@pytest.mark.parametrize("ca_rest", [1e-4, 0.0])
def test_without_calcium_channels_starts_at_ca_rest(
    hh_model: Neuron, ca_rest: float
) -> None:
    """With no Ca²⁺ influx, the dynamics rest at exactly ``ca_rest``.

    Args:
        hh_model: The squid giant axon neuron, which has no Ca²⁺ channel.
        ca_rest: Resting Ca²⁺ of the dynamics in mM.
    """
    neuron = replace(
        hh_model,
        calcium_dynamics=CalciumDynamics(alpha_ca=1e-3, tau_ca=50.0, ca_rest=ca_rest),
    )
    assert _voltage_clamp_initial_ca_i(neuron, -20.0) == ca_rest


@pytest.mark.parametrize("preset_name", CALCIUM_PRESETS)
@pytest.mark.parametrize("v_hold", [-70.0, -50.0])
def test_starting_calcium_is_at_rest_at_the_held_voltage(
    preset_name: str, v_hold: float
) -> None:
    """The Ca²⁺ ODE does not move Ca²⁺ at the starting level.

    Args:
        preset_name: Neuron preset with Ca²⁺ dynamics.
        v_hold: First command voltage in mV.
    """
    neuron = NEURON_PRESETS[preset_name]()
    cd = neuron.calcium_dynamics
    assert cd is not None
    ca_i = _voltage_clamp_initial_ca_i(neuron, v_hold)
    # Relative to the scale of the relaxation term at that Ca²⁺.
    assert _calcium_derivative(neuron, v_hold, ca_i) == pytest.approx(
        0.0, abs=1e-9 * ca_i / cd.tau_ca
    )


@pytest.mark.parametrize("preset_name", CALCIUM_PRESETS)
def test_starting_calcium_depends_on_the_held_voltage(preset_name: str) -> None:
    """Depolarized holding opens Ca²⁺ channels and raises the starting Ca²⁺.

    Args:
        preset_name: Neuron preset with Ca²⁺ dynamics.
    """
    neuron = NEURON_PRESETS[preset_name]()
    cd = neuron.calcium_dynamics
    assert cd is not None
    ca_hyperpolarized = _voltage_clamp_initial_ca_i(neuron, -120.0)
    ca_depolarized = _voltage_clamp_initial_ca_i(neuron, -50.0)
    assert ca_hyperpolarized >= cd.ca_rest
    assert ca_depolarized > ca_hyperpolarized
