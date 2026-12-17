"""Voltage-clamp results for gates whose rates do or do not read ca_i.

A Ca²⁺-gated channel follows Ca²⁺ as it changes, and adding a Ca²⁺-dependent
term that contributes nothing to a Ca²⁺-free rate leaves its trace unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from neuroclamp import CalciumDynamics, ClampState, Neuron, simulate_voltage_clamp
from neuroclamp.channels import (
    GatingVariable,
    IonChannel,
    IonSpecies,
    NernstSpec,
    alpha_n,
    beta_n,
)
from neuroclamp.rates import Const, Hill, Rate, inf_tau

_KD_MM = 5e-4
_HILL_N = 4
_TAU_Q_MS = 1.0


def _hill(V: float, ca_i: float) -> float:
    """Return the fraction of Ca²⁺-bound sites, as a plain function.

    Args:
        V: Membrane voltage in mV (ignored).
        ca_i: Intracellular Ca²⁺ concentration in mM.

    Returns:
        ``ca_i**n / (ca_i**n + kd**n)``.
    """
    return ca_i**_HILL_N / (ca_i**_HILL_N + _KD_MM**_HILL_N)


def _expression_rates() -> tuple[Rate, Rate]:
    """Build the Ca²⁺ gate's rates from rate expressions.

    Returns:
        ``(alpha, beta)``.
    """
    return inf_tau(Hill(_KD_MM, _HILL_N), _TAU_Q_MS)


def _calcium_gated_neuron(q_rates: tuple[Rate, Rate]) -> Neuron:
    """Build a cell whose Ca²⁺ influx opens a Ca²⁺-gated K⁺ channel.

    A constantly open Ca²⁺ channel loads the cell with Ca²⁺, and a K⁺ channel
    with one gate ``q`` relaxes toward the Hill fraction of that Ca²⁺.

    Args:
        q_rates: ``(alpha, beta)`` of the Ca²⁺-gated K⁺ channel's gate.

    Returns:
        The neuron.
    """
    ca_channel = IonChannel(
        name="CaOpen",
        g_max=0.05,
        gating_variables=(
            GatingVariable(
                "o",
                1,
                Const(1.0),
                Const(0.0),
            ),
        ),
        reversal_spec=NernstSpec(IonSpecies.CALCIUM),
        carries_calcium=True,
    )
    k_ca_channel = IonChannel(
        name="KCa",
        g_max=1.0,
        gating_variables=(GatingVariable("q", 1, *q_rates),),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    return Neuron(
        channels=(ca_channel, k_ca_channel),
        calcium_dynamics=CalciumDynamics(alpha_ca=0.002, tau_ca=20.0, ca_rest=5e-5),
    )


def test_voltage_clamp_gate_follows_calcium_as_it_rises() -> None:
    """A Ca²⁺-gated gate tracks the Ca²⁺ that accumulates during a step.

    Starting from resting Ca²⁺ with the gate closed and held at 0 mV, the
    Ca²⁺ channel raises Ca²⁺ well above ``kd``, so the gate opens.  A gate
    whose rates were frozen at the starting Ca²⁺ would stay closed.
    """
    neuron = _calcium_gated_neuron(_expression_rates())
    assert neuron.calcium_dynamics is not None
    result = simulate_voltage_clamp(
        neuron,
        np.full(8001, 0.0),
        initial_state=ClampState(
            V=0.0,
            gating={"o": 1.0, "q": 0.0},
            ca_i=neuron.calcium_dynamics.ca_rest,
        ),
    )

    ca_end = float(result["ca_i"][-1])
    assert ca_end > 2 * _KD_MM
    assert result["q"][0] < 0.01
    assert result["q"][-1] == pytest.approx(_hill(0.0, ca_end), abs=1e-3)


def test_adding_a_calcium_term_that_contributes_nothing_changes_nothing() -> None:
    """Voltage clamp gives the same trace when a Ca²⁺-free rate reads ca_i.

    The HH K⁺ gate's rates do not read ca_i; adding a term that is zero for
    every ca_i makes them Ca²⁺-dependent without changing their values.
    """

    def neuron_with(add_term: bool) -> Neuron:
        """Build an HH K⁺ channel, optionally with a zero Ca²⁺-dependent term.

        Args:
            add_term: Whether to add ``0 * Hill`` to each rate.

        Returns:
            The neuron.
        """

        def rate(r: Rate) -> Rate:
            """Return the rate, plus a Ca²⁺-dependent term that is zero.

            Args:
                r: The rate to extend.

            Returns:
                The rate, or the rate plus ``0 * Hill`` when *add_term*.
            """
            return r + 0.0 * Hill(1.0, 1) if add_term else r

        channel = IonChannel(
            name="K",
            g_max=36.0,
            gating_variables=(GatingVariable("n", 4, rate(alpha_n), rate(beta_n)),),
            reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
        )
        return Neuron(channels=(channel,))

    protocol = np.concatenate([np.full(400, -80.0), np.full(800, 10.0)])
    plain = simulate_voltage_clamp(neuron_with(False), protocol)
    with_term = simulate_voltage_clamp(neuron_with(True), protocol)
    np.testing.assert_array_equal(plain, with_term)
