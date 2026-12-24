"""Dedicated membrane test for passive membrane property characterization.

Provides :func:`run_membrane_test` which applies a fixed small hyperpolarizing
current step to a **passive-only** copy of the neuron and extracts its input
resistance, membrane time constant, and membrane capacitance as
:class:`~neuroclamp.analysis.passive_properties.PassiveProperties`.

In patch-clamp physiology a membrane test (or "seal test") is run at the start
of every recording to verify seal quality and obtain baseline passive properties.
The standard technique blocks voltage-gated channels (TTX for Na⁺, TEA for K⁺)
so the recorded response reflects only the passive RC membrane rather than
being contaminated by slow gating relaxations.

This module simulates the same procedure: only ungated (passive) channels are
retained on a copy of the neuron, and the resting potential is set to the leak
equilibrium (E_L) so the step response is a clean single exponential. The
resulting R_in, τ_m, and C_m match the set membrane parameters rather than the
apparent (gating-contaminated) values from the full model.

Constants:
    MEMBRANE_TEST_CURRENT: Fixed step amplitude in µA/cm² (hyperpolarizing).
    MEMBRANE_TEST_PRE_MS: Pre-stimulus duration in ms.
    MEMBRANE_TEST_STEP_MS: Step duration in ms.
    MEMBRANE_TEST_POST_MS: Post-stimulus duration in ms.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import curve_fit

from neuroclamp._spec import _V_CLAMP_MAX, _V_CLAMP_MIN
from neuroclamp.analysis.passive_properties import (
    PassiveProperties,
    density_to_absolute_c_m,
    density_to_absolute_r_in,
)
from neuroclamp.clamp_simulations import simulate_current_clamp
from neuroclamp.constants import SIM_SAMPLING_FREQ
from neuroclamp.neuron import Neuron
from neuroclamp.protocols.clamp_protocol import CurrentStepProtocol

#: Injected current amplitude in µA/cm².  Hyperpolarizing, as in a recording.
#: The step charges a membrane by at most I·t/C_m, so within 250 ms this
#: current moves even a 0.1 µF/cm² membrane by no more than 12.5 mV.  The
#: voltage therefore stays clear of the simulator's voltage limits however weak
#: the leak is, unless E_L itself lies close to one.  The simulation has no
#: noise, so a small response is measured as accurately as a large one.
MEMBRANE_TEST_CURRENT: float = -0.005

#: Duration of the pre-stimulus baseline period in ms.
MEMBRANE_TEST_PRE_MS: float = 10.0

#: Duration of the current step in ms.  Spans at least 5·τ_m for every preset
#: (at most τ_m = 25 ms).  A slower membrane does not settle within the step;
#: the fit finds its steady state from the part of the response that is there.
MEMBRANE_TEST_STEP_MS: float = 250.0

#: Duration of the post-stimulus recovery period in ms.
MEMBRANE_TEST_POST_MS: float = 10.0

#: Initial guess for the membrane time constant in ms.
_TAU_INITIAL_GUESS_MS: float = 5.0


def _step_response(t: np.ndarray, r_in: float, tau: float) -> np.ndarray:
    """Return a passive membrane's deflection per unit of step current.

    Args:
        t: Time since the step's onset in ms.
        r_in: Input resistance in kΩ·cm².
        tau: Membrane time constant in ms.

    Returns:
        ``r_in * (1 - exp(-t / tau))`` in kΩ·cm².
    """
    return -r_in * np.expm1(-t / tau)


def run_membrane_test(neuron: Neuron) -> PassiveProperties:
    """Run a dedicated membrane test on the given neuron and extract passive properties.

    Constructs a passive-only copy of the neuron — only ungated channels are
    retained, and ``v_rest`` is set to the leak equilibrium (E_L) — to simulate
    the equivalent of pharmacological channel block (TTX + TEA).  This ensures
    the step response is a clean single exponential driven by the passive RC
    circuit, giving an accurate R_in, τ_m, and C_m rather than values
    contaminated by K⁺ channel deactivation sag.

    Passive channels are identified by ``ch.gating_variables == ()``; their
    ``g_max`` (along with the neuron's ``C_m``, ion concentrations, and
    temperature) is preserved so R_in = 1 / Σ g_max and C_m match the
    configured membrane parameters.

    R_in and τ_m come from one fit of ``V(t) = E_L + I·R_in·(1 - exp(-t/τ_m))``
    to the whole step, and C_m is τ_m / R_in.  The model is exact for a
    passive membrane; only a τ_m close to the simulation's sample interval is
    less accurate (2% high when equal to it).  Taking R_in from the fit, rather
    than from the voltage at the end of the step, keeps it right for a membrane
    too slow to settle.

    When ``neuron.area_cm2`` is set, the returned :class:`PassiveProperties`
    carries absolute MΩ / pF counterparts alongside the per-area density
    values.  When it is ``None``, only density values are populated.

    Args:
        neuron: A fully configured :class:`~neuroclamp.neuron.Neuron` instance.
            Only its ungated channels survive the passive copy; gated channels
            (Na, K, auxiliary) are blocked.  ``neuron.area_cm2``, if set, is
            kept on the copy, so absolute units are populated.

    Returns:
        The passive properties of the neuron's membrane.

    Raises:
        ValueError: If the neuron has no leak conductance, which leaves its
            input resistance unbounded, or one so weak that the fit does not
            converge; if τ_m = C_m / Σ g_max is shorter than the simulation's
            sample interval, which cannot resolve it; or if E_L is so extreme
            that the voltage reaches the simulator's limits.
    """
    # Effective leak equilibrium: weighted average of each passive channel's
    # reversal potential.  This is the zero-current voltage of the passive
    # circuit: Σ g_max_i * (V - E_i) = 0  →  V = Σ g_max_i * E_i / Σ g_max_i.
    passive_channels = tuple(ch for ch in neuron.channels if not ch.gating_variables)
    g_total = sum(ch.g_max for ch in passive_channels)
    if g_total <= 0:
        raise ValueError(
            "The neuron has no leak conductance, so its input resistance is "
            "unbounded and the membrane test has nothing to measure."
        )
    sample_interval = 1000.0 / SIM_SAMPLING_FREQ
    if neuron.C_m / g_total < sample_interval:
        raise ValueError(
            f"The membrane time constant, {neuron.C_m / g_total:.3g} ms, is shorter "
            f"than the simulation's {sample_interval:g} ms sample interval, so the "
            "membrane test cannot measure it."
        )
    e_l = (
        sum(ch.g_max * ch.reversal_potential(neuron) for ch in passive_channels)
        / g_total
    )

    # Passive-only neuron: only ungated channels survive.  Equivalent to
    # pharmacological channel block in a real experiment — guarantees a pure RC
    # circuit regardless of which gated channels the original neuron carried.
    # Without calcium dynamics [Ca²⁺]_i stays at Ca_in, so the reversal potential
    # of an ungated Ca²⁺ channel holds still during the step.
    passive_neuron = dataclasses.replace(
        neuron, channels=passive_channels, v_rest=e_l, calcium_dynamics=None
    )

    protocol = CurrentStepProtocol(
        sampling_frequency=SIM_SAMPLING_FREQ,
        pre_stimulus_duration=MEMBRANE_TEST_PRE_MS,
        stimulus_duration=MEMBRANE_TEST_STEP_MS,
        post_stimulus_duration=MEMBRANE_TEST_POST_MS,
        min_stimulus=MEMBRANE_TEST_CURRENT,
        max_stimulus=MEMBRANE_TEST_CURRENT,
        stimulus_step=0.0,
    )
    sweep = simulate_current_clamp(passive_neuron, protocol.stimulus)[0]
    voltage = sweep["voltage"]
    if voltage.min() <= _V_CLAMP_MIN or voltage.max() >= _V_CLAMP_MAX:
        raise ValueError(
            f"The leak reversal potential, {e_l:.1f} mV, is too close to the "
            f"simulator's voltage limits ({_V_CLAMP_MIN:g} to {_V_CLAMP_MAX:g} mV) "
            "for the membrane test."
        )
    start_ms, end_ms = protocol.stimulus_window_ms
    time = protocol.time_ms
    in_step = (time >= start_ms) & (time < end_ms)
    # Dividing by the current first gives the fit values of order R_in, so the
    # optimizer's absolute tolerances do not depend on the size of the step.
    response = (voltage[in_step] - e_l) / MEMBRANE_TEST_CURRENT
    try:
        (r_in, tau), _ = curve_fit(
            _step_response,
            time[in_step] - start_ms,
            response,
            p0=(response[-1], _TAU_INITIAL_GUESS_MS),
            bounds=(0.0, np.inf),
        )
    except RuntimeError as exc:
        # Happens only when τ_m is millions of times the step, so that the
        # response is almost a straight line.
        raise ValueError(
            "The neuron's leak conductance is too weak for the membrane test to "
            "measure: its time constant is far longer than the test step."
        ) from exc
    r_in, tau = float(r_in), float(tau)
    c_m = tau / r_in
    return PassiveProperties(
        input_resistance=r_in,
        time_constant=tau,
        membrane_capacitance=c_m,
        input_resistance_mohm=density_to_absolute_r_in(r_in, neuron.area_cm2),
        membrane_capacitance_pf=density_to_absolute_c_m(c_m, neuron.area_cm2),
        area_cm2=neuron.area_cm2,
    )
