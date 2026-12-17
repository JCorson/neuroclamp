"""The integrator reproduces closed-form solutions and converges at fourth order.

Every neuron here is built from explicit parameters, so the expected values
follow from the equations alone rather than from a preset's tuning.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import neuroclamp as nc
from neuroclamp import Neuron, _rust_backend
from neuroclamp.channels import GatingVariable, IonChannel, IonSpecies, NernstSpec
from neuroclamp.rates import Exp, ExpLinear, Hill, Sigmoid, inf_tau

_DT = _rust_backend._DT_MS


def test_passive_membrane_follows_the_rc_closed_form() -> None:
    """A leak-only membrane charges exponentially with tau = C_m / g."""
    g_leak = 0.1
    neuron = Neuron(
        channels=(
            IonChannel(
                "L",
                g_max=g_leak,
                gating_variables=(),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            ),
        ),
        C_m=1.0,
    )
    e_leak = neuron.reversal_potentials["L"]
    neuron = dataclasses.replace(neuron, v_rest=e_leak)
    tau = neuron.C_m / g_leak
    current = 1.0
    v_inf = e_leak + current / g_leak

    stim = np.zeros(2401)
    stim[400:] = current
    result = nc.simulate_current_clamp(neuron, stim)

    t = result["time"]
    onset = 400 * _DT
    expected = np.where(
        np.arange(t.size) <= 400,
        e_leak,
        v_inf + (e_leak - v_inf) * np.exp(-(t - onset) / tau),
    )
    np.testing.assert_allclose(result["voltage"], expected, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(
        result["IL"], g_leak * (result["voltage"] - e_leak), rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(result["Itotal"], result["IL"], rtol=0.0, atol=1e-12)


def _relaxation_neuron() -> Neuron:
    """Build a neuron whose single channel has three differently shaped gates.

    Returns:
        A neuron with no Ca²⁺ dynamics, so Ca²⁺ stays at its set value.
    """
    gate_a = GatingVariable("a", 3, Exp(0.2, -40.0, 20.0), Exp(0.2, -40.0, -20.0))
    gate_b = GatingVariable("b", 1, *inf_tau(Sigmoid(1.0, -60.0, -8.0), 4.0))
    gate_c = GatingVariable(
        "c", 1, *inf_tau(Hill(1e-4, 2) * Sigmoid(1.0, -30.0, 10.0), 2.0)
    )
    channel = IonChannel(
        "X",
        g_max=10.0,
        gating_variables=(gate_a, gate_b, gate_c),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    base = Neuron(channels=(channel,))
    return dataclasses.replace(base, Q10=3.0, T_ref=base.T - 10.0)


def test_voltage_clamp_gates_relax_exponentially() -> None:
    """Each gate relaxes to its steady state with rate phi * (alpha + beta)."""
    neuron = _relaxation_neuron()
    phi = neuron.q10_factor
    assert phi == pytest.approx(3.0)
    ca = neuron.Ca_in
    gates = neuron.all_gating_variables

    v_hold, v_step = -80.0, -20.0
    command = np.full(2401, v_hold)
    command[400:1600] = v_step
    result = nc.simulate_voltage_clamp(neuron, command)
    t = result["time"]

    def rates(gate: GatingVariable, v: float) -> tuple[float, float]:
        """Return a gate's steady state and relaxation rate at a voltage.

        Args:
            gate: The gate to evaluate.
            v: Voltage in mV.

        Returns:
            The steady state and the rate phi * (alpha + beta) in 1/ms.
        """
        a, b = gate.alpha(v, ca), gate.beta(v, ca)
        return a / (a + b), phi * (a + b)

    start = 399 * _DT  # the step at index 400 uses command[400] from sample 399
    end = 1599 * _DT
    for gate in gates:
        x_hold, _ = rates(gate, v_hold)
        x_step, k_step = rates(gate, v_step)
        _, k_hold = rates(gate, v_hold)
        x_end = x_step + (x_hold - x_step) * np.exp(-(end - start) * k_step)
        expected = np.full(t.size, x_hold)
        mid = (t >= start) & (t <= end)
        expected[mid] = x_step + (x_hold - x_step) * np.exp(-(t[mid] - start) * k_step)
        late = t > end
        expected[late] = x_hold + (x_end - x_hold) * np.exp(-(t[late] - end) * k_hold)
        np.testing.assert_allclose(
            result[gate.name][:400], x_hold, rtol=0.0, atol=1e-12, err_msg=gate.name
        )
        # The tolerance covers RK4 truncation at the fixed step: about 4.7e-7
        # for gate a's fast relaxation (k * dt of about 0.11).  A wrong onset
        # sample or phi would be off by about 1e-2.
        np.testing.assert_allclose(
            result[gate.name], expected, rtol=0.0, atol=1e-6, err_msg=gate.name
        )

    e_x = neuron.reversal_potentials["X"]
    open_fraction = result["a"] ** 3 * result["b"] * result["c"]
    np.testing.assert_allclose(
        result["IX"], 10.0 * open_fraction * (result["voltage"] - e_x), rtol=1e-6
    )
    np.testing.assert_allclose(result["Itotal"], result["IX"], rtol=1e-6)


def test_current_clamp_gate_relaxation_follows_q10_closed_form() -> None:
    """A current-clamp gate at fixed voltage relaxes at rate phi * (alpha + beta)."""
    gate = GatingVariable("x", 1, *inf_tau(Sigmoid(1.0, -60.0, -8.0), 4.0))
    gated = IonChannel(
        "X",
        g_max=0.0,
        gating_variables=(gate,),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    leak = IonChannel(
        "L",
        g_max=0.1,
        gating_variables=(),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    base = Neuron(channels=(gated, leak))
    e_leak = base.reversal_potentials["L"]
    neuron = dataclasses.replace(base, v_rest=e_leak, Q10=3.0, T_ref=base.T - 10.0)
    phi = neuron.q10_factor
    assert phi == pytest.approx(3.0)

    alpha = gate.alpha(e_leak, neuron.Ca_in)
    beta = gate.beta(e_leak, neuron.Ca_in)
    x_inf = alpha / (alpha + beta)
    x0 = 0.2
    assert abs(x0 - x_inf) > 0.1

    result = nc.simulate_current_clamp(
        neuron, np.zeros(2401), initial_state=nc.ClampState(V=e_leak, gating={"x": x0})
    )

    t = np.arange(2401) * _DT
    np.testing.assert_allclose(result["time"], t, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(result["voltage"], e_leak, rtol=0.0, atol=1e-12)
    expected = x_inf + (x0 - x_inf) * np.exp(-t * phi * (alpha + beta))
    assert result["x"][0] == pytest.approx(x0, abs=1e-12)
    # RK4 truncation here is about 3e-10; ignoring phi would be off by about 0.3.
    np.testing.assert_allclose(result["x"], expected, rtol=0.0, atol=1e-8)


def _hodgkin_huxley_neuron() -> Neuron:
    """Build a Hodgkin-Huxley neuron with explicit parameters and no Q10 scaling.

    Returns:
        A squid-axon-style neuron whose rates need no temperature correction.
    """
    sodium = IonChannel(
        "Na",
        g_max=120.0,
        gating_variables=(
            GatingVariable("m", 3, ExpLinear(0.1, -40.0, 10.0), Exp(4.0, -65.0, -18.0)),
            GatingVariable("h", 1, Exp(0.07, -65.0, -20.0), Sigmoid(1.0, -35.0, 10.0)),
        ),
        reversal_spec=NernstSpec(IonSpecies.SODIUM),
    )
    potassium = IonChannel(
        "K",
        g_max=36.0,
        gating_variables=(
            GatingVariable(
                "n", 4, ExpLinear(0.01, -55.0, 10.0), Exp(0.125, -65.0, -80.0)
            ),
        ),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    leak = IonChannel(
        "L",
        g_max=0.3,
        gating_variables=(),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    base = Neuron(
        channels=(sodium, potassium, leak),
        v_rest=-65.0,
        Na_out=440.0,
        Na_in=50.0,
        K_out=20.0,
        K_in=400.0,
    )
    return dataclasses.replace(base, T_ref=base.T)


def _constant_current_voltage(
    neuron: Neuron, dt: float, duration_ms: float
) -> np.ndarray:
    """Integrate a constant current step from steady state at a given dt.

    Args:
        neuron: The neuron to integrate.
        dt: Time step in ms.
        duration_ms: Simulated duration in ms.

    Returns:
        The voltage trace, with one sample per time step plus the initial one.
    """
    n_steps = round(duration_ms / dt)
    gates = {
        g.name: g.alpha(neuron.v_rest, neuron.Ca_in)
        / (g.alpha(neuron.v_rest, neuron.Ca_in) + g.beta(neuron.v_rest, neuron.Ca_in))
        for g in neuron.all_gating_variables
    }
    model, (gates0,) = _rust_backend._prepare(neuron, [gates])
    (columns,) = model.simulate_current_clamp_batch(
        [np.full(n_steps + 1, 20.0)], neuron.v_rest, gates0, neuron.Ca_in, dt
    )
    return columns[:, 0]


def test_rk4_converges_at_fourth_order() -> None:
    """Halving the time step shrinks the error of a spiking trace by about 16."""
    neuron = _hodgkin_huxley_neuron()
    duration = 20.0
    # The asymptotic order shows once the step resolves the spike upstroke, so
    # the coarsest step is a quarter of the simulation time step.
    h = _DT / 4
    coarse = _constant_current_voltage(neuron, h, duration)
    half = _constant_current_voltage(neuron, h / 2, duration)[::2]
    quarter = _constant_current_voltage(neuron, h / 4, duration)[::4]
    assert coarse.shape == half.shape == quarter.shape

    finest = float(np.max(np.abs(half - quarter)))
    ratio = float(np.max(np.abs(coarse - half))) / finest
    assert float(np.max(quarter)) > 0.0
    assert finest > 1e-9
    assert 15.0 < ratio < 18.5
