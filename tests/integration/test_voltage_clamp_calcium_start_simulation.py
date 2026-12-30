"""Voltage-clamp runs start Ca²⁺ at rest at the first command voltage.

Gates and intracellular Ca²⁺ start together at the steady state of the
clamped cell, so holding at the first voltage changes nothing: Ca²⁺ and the
holding current stay flat from the first sample.
"""

from __future__ import annotations

import numpy as np
import pytest

import neuroclamp as nc
from neuroclamp.clamp_simulations import (
    _initialize_gating_variables,
    _voltage_clamp_initial_ca_i,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    DOPAMINERGIC,
    IV_CURVE,
    PURKINJE,
    STEADY_STATE_INACTIVATION,
    STN,
    THALAMIC_RELAY,
    TRN,
)

CALCIUM_PRESETS = [THALAMIC_RELAY, CA1_PYRAMIDAL, DOPAMINERGIC, STN, TRN, PURKINJE]


@pytest.mark.parametrize("v_hold", [-70.0, -50.0])
@pytest.mark.parametrize("preset_name", CALCIUM_PRESETS)
def test_holding_segment_is_flat(preset_name: str, v_hold: float) -> None:
    """Holding at the first command voltage leaves Ca²⁺ and current unchanged.

    Args:
        preset_name: Neuron preset with Ca²⁺ dynamics.
        v_hold: Holding voltage in mV; at -50 mV the Ca²⁺ channels conduct
            more and the starting Ca²⁺ lies further from ``ca_rest``.
    """
    neuron = nc.NEURON_PRESETS[preset_name]()
    protocol = np.full(2001, v_hold)  # 50 ms
    result = nc.simulate_voltage_clamp(neuron, protocol)
    ca_i = np.asarray(result["ca_i"])
    i_total = np.asarray(result["Itotal"])
    assert np.max(np.abs(ca_i - ca_i[0])) < 1e-12
    assert np.max(np.abs(i_total - i_total[0])) < 1e-9


@pytest.mark.parametrize("preset_name", [THALAMIC_RELAY, CA1_PYRAMIDAL])
def test_batch_sweeps_start_calcium_at_their_own_first_voltage(
    preset_name: str,
) -> None:
    """Each sweep of a family starts Ca²⁺ at rest at its own first voltage.

    Steady-State Inactivation conditions every sweep at a different voltage,
    so each starts at a different Ca²⁺, and each still equals its single run.

    Args:
        preset_name: Neuron preset with Ca²⁺ dynamics.
    """
    neuron = nc.NEURON_PRESETS[preset_name]()
    sweeps = nc.build_protocol_from_preset(
        STEADY_STATE_INACTIVATION, preset_name
    ).stimulus
    batch = nc.simulate_voltage_clamp(neuron, sweeps)
    starts = [float(result["ca_i"][0]) for result in batch]
    expected = [_voltage_clamp_initial_ca_i(neuron, float(p[0])) for p in sweeps]
    assert starts == pytest.approx(expected, rel=1e-12)
    assert len(set(starts)) > 1
    for sweep, result in zip(sweeps, batch, strict=True):
        np.testing.assert_array_equal(result, nc.simulate_voltage_clamp(neuron, sweep))


def test_initial_state_without_calcium_matches_a_fresh_run() -> None:
    """With no Ca²⁺ given, a run from steady-state gates equals a fresh run."""
    neuron = nc.NEURON_PRESETS[THALAMIC_RELAY]()
    protocol = nc.build_protocol_from_preset(IV_CURVE, THALAMIC_RELAY).stimulus[0]
    v0 = float(protocol[0])
    gates = _initialize_gating_variables(
        neuron, v0, _voltage_clamp_initial_ca_i(neuron, v0)
    )
    np.testing.assert_array_equal(
        nc.simulate_voltage_clamp(
            neuron,
            protocol,
            initial_state=nc.ClampState(V=float(protocol[0]), gating=gates),
        ),
        nc.simulate_voltage_clamp(neuron, protocol),
    )


def test_initial_state_keeps_an_explicit_calcium() -> None:
    """An explicit starting Ca²⁺ is used as given."""
    neuron = nc.NEURON_PRESETS[THALAMIC_RELAY]()
    protocol = np.full(41, -70.0)
    gates = _initialize_gating_variables(neuron, -70.0, 2e-4)
    result = nc.simulate_voltage_clamp(
        neuron,
        protocol,
        initial_state=nc.ClampState(V=float(protocol[0]), gating=gates, ca_i=2e-4),
    )
    assert float(result["ca_i"][0]) == 2e-4


def test_current_clamp_still_starts_at_ca_init() -> None:
    """Current clamp starts Ca²⁺ at ``ca_init``, the equilibrium at ``v_rest``."""
    neuron = nc.NEURON_PRESETS[THALAMIC_RELAY]()
    assert neuron.calcium_dynamics is not None
    assert neuron.calcium_dynamics.ca_init is not None
    result = nc.simulate_current_clamp(neuron, np.zeros(41))
    assert float(result["ca_i"][0]) == neuron.calcium_dynamics.ca_init
