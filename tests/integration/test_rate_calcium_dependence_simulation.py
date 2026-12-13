"""Voltage-clamp results for gates whose rates do or do not read ca_i.

The voltage-clamp integrators may evaluate a Ca²⁺-free rate once per voltage
instead of at every RK4 stage.  These tests pin down the behavior that
optimization must preserve: a Ca²⁺-gated channel follows Ca²⁺ as it changes,
whichever way its rate declares that dependence, and treating a Ca²⁺-free
rate as Ca²⁺-dependent changes nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from neuroclamp import (
    CalciumDynamics,
    Neuron,
    simulate_voltage_clamp,
    simulate_voltage_clamp_from_state,
)
from neuroclamp.channels import (
    GatingVariable,
    IonChannel,
    IonSpecies,
    NernstSpec,
    alpha_n,
    beta_n,
)
from neuroclamp.rates import (
    CalciumDependentFn,
    Hill,
    Rate,
    VoltageOnlyFn,
    inf_tau,
)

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


class _UndeclaredHillAlpha(Rate):
    """A Ca²⁺-dependent rate that subclasses ``Rate`` without declaring it."""

    def __call__(self, V: float, ca_i: float) -> float:
        """Return the forward rate of a gate relaxing to the Hill fraction.

        Args:
            V: Membrane voltage in mV (ignored).
            ca_i: Intracellular Ca²⁺ concentration in mM.

        Returns:
            The rate in 1/ms.
        """
        return _hill(V, ca_i) / _TAU_Q_MS


class _UndeclaredHillBeta(Rate):
    """The backward rate paired with :class:`_UndeclaredHillAlpha`."""

    def __call__(self, V: float, ca_i: float) -> float:
        """Return the backward rate of a gate relaxing to the Hill fraction.

        Args:
            V: Membrane voltage in mV (ignored).
            ca_i: Intracellular Ca²⁺ concentration in mM.

        Returns:
            The rate in 1/ms.
        """
        return (1.0 - _hill(V, ca_i)) / _TAU_Q_MS


def _expression_rates() -> tuple[Rate, Rate]:
    """Build the Ca²⁺ gate's rates from rate expressions.

    Returns:
        ``(alpha, beta)``.
    """
    return inf_tau(Hill(_KD_MM, _HILL_N), _TAU_Q_MS)


def _adapter_rates() -> tuple[Rate, Rate]:
    """Build the Ca²⁺ gate's rates from declared plain-function adapters.

    Returns:
        ``(alpha, beta)``.
    """
    return (
        CalciumDependentFn(lambda V, ca: _hill(V, ca) / _TAU_Q_MS),
        CalciumDependentFn(lambda V, ca: (1.0 - _hill(V, ca)) / _TAU_Q_MS),
    )


def _undeclared_rates() -> tuple[Rate, Rate]:
    """Build the Ca²⁺ gate's rates from ``Rate`` subclasses that declare nothing.

    Returns:
        ``(alpha, beta)``.
    """
    return _UndeclaredHillAlpha(), _UndeclaredHillBeta()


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
                VoltageOnlyFn(lambda V, ca: 1.0),
                VoltageOnlyFn(lambda V, ca: 0.0),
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


@pytest.mark.parametrize(
    "make_rates",
    [_expression_rates, _adapter_rates, _undeclared_rates],
    ids=["expression", "adapter", "undeclared"],
)
def test_voltage_clamp_gate_follows_calcium_as_it_rises(make_rates) -> None:
    """A Ca²⁺-gated gate tracks the Ca²⁺ that accumulates during a step.

    Starting from resting Ca²⁺ with the gate closed and held at 0 mV, the
    Ca²⁺ channel raises Ca²⁺ well above ``kd``, so the gate opens.  A gate
    whose rates were frozen at the starting Ca²⁺ would stay closed.

    Args:
        make_rates: Builds the gate's rates in one of the supported ways.
    """
    neuron = _calcium_gated_neuron(make_rates())
    assert neuron.calcium_dynamics is not None
    result = simulate_voltage_clamp_from_state(
        neuron,
        np.full(8001, 0.0),  # 200 ms
        {"o": 1.0, "q": 0.0},
        initial_ca_i=neuron.calcium_dynamics.ca_rest,
    )

    ca_end = float(result["ca_i"][-1])
    assert ca_end > 2 * _KD_MM
    assert result["q"][0] < 0.01
    assert result["q"][-1] == pytest.approx(_hill(0.0, ca_end), abs=1e-3)


def test_declaring_a_calcium_free_rate_as_calcium_dependent_changes_nothing() -> None:
    """Voltage clamp gives the same trace however a Ca²⁺-free rate is declared.

    The HH K⁺ gate's rates do not read ca_i; wrapping them as
    Ca²⁺-dependent only changes how often they are evaluated.
    """

    def neuron_with(wrap) -> Neuron:
        """Build an HH K⁺ channel whose rates are wrapped by *wrap*.

        Args:
            wrap: ``VoltageOnlyFn`` or ``CalciumDependentFn``.

        Returns:
            The neuron.
        """
        channel = IonChannel(
            name="K",
            g_max=36.0,
            gating_variables=(GatingVariable("n", 4, wrap(alpha_n), wrap(beta_n)),),
            reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
        )
        return Neuron(channels=(channel,))

    protocol = np.concatenate([np.full(400, -80.0), np.full(800, 10.0)])
    declared_free = simulate_voltage_clamp(neuron_with(VoltageOnlyFn), protocol)
    declared_dependent = simulate_voltage_clamp(
        neuron_with(CalciumDependentFn), protocol
    )
    np.testing.assert_array_equal(declared_free, declared_dependent)
