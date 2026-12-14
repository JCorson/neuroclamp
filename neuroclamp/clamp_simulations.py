"""Clamp simulation functions for the conductance-based neuron model.

This module contains functions for voltage clamp and current clamp experiments
that can be performed on :class:`~neuroclamp.Neuron` objects.

Both clamp modes use a unified gating-state dictionary that covers all channels
(core Na/K/leak and any additional channels) and a single RK4 integrator path.
"""

import functools
import logging
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from scipy.optimize import brentq

from .channels.base import _CA_NERNST_FLOOR
from .constants import SIM_SAMPLING_FREQ

if TYPE_CHECKING:
    from typing import Any

    from .neuron import Neuron

    class _StructuredDtype:
        """Dtype stub for structured arrays — ``names`` is always set."""

        names: tuple[str, ...]

    class SimulationResult(np.ndarray[Any, Any]):
        """A NumPy structured array with named dtype fields.

        Each element represents one time step. In both clamp modes the fields
        are, in order, ``"time"``, ``"voltage"``, per-channel currents (e.g.
        ``"INa"``, ``"IK"``), ``"Itotal"``, gating variables, and optionally
        ``"ca_i"``.
        """

        dtype: _StructuredDtype  # type: ignore[assignment]

else:
    SimulationResult = np.ndarray

logger = logging.getLogger(__name__)

#: Simulation backends: the pure-Python integrators, the same integrators
#: compiled in Rust (``neuroclamp._core``), or ``"auto"``, which picks Rust
#: when the neuron can be compiled and Python otherwise.
Backend = Literal["python", "rust", "auto"]

#: A backend after ``"auto"`` has been resolved.
_Engine = Literal["python", "rust"]

#: Voltage clamp bounds for the current-clamp RK4 integrator (mV).
#: Physiological voltages span ~[-90, +60] mV; ±150 mV covers all reversal
#: potentials (Ca²⁺ ~+120 mV, Na⁺ ~+60 mV, K⁺ ~-90 mV) with margin while
#: preventing numerical runaway during extreme stimulus inputs.
_V_CLAMP_MIN: float = -150.0
_V_CLAMP_MAX: float = 150.0


def _clamp_v(v: float) -> float:
    """Clamp membrane voltage to the numerical safety range.

    Constrains voltage to [_V_CLAMP_MIN, _V_CLAMP_MAX] to prevent runaway
    integration when extreme external currents are applied.

    Args:
        v: Membrane voltage in mV.

    Returns:
        Voltage clamped to [_V_CLAMP_MIN, _V_CLAMP_MAX] in mV.
    """
    return max(_V_CLAMP_MIN, min(_V_CLAMP_MAX, v))


def _setup_simulation(
    num_time_steps: int, sampling_frequency: float
) -> tuple[float, np.ndarray]:
    """Allocate time array for a simulation run and return the time step.

    Args:
        num_time_steps: Total number of time steps in the simulation.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Tuple of (time_step, time_array) where time_step is in milliseconds.
    """
    time_step = 1.0 / sampling_frequency * 1000.0
    actual_simulation_time = (num_time_steps - 1) * time_step
    time_array = np.linspace(0, actual_simulation_time, num_time_steps)
    return time_step, time_array


def _initialize_gating_variables(
    neuron: "Neuron",
    initial_voltage: float,
    ca_i: float = 0.0,
) -> dict[str, float]:
    """Compute steady-state gating variables at a given initial voltage.

    Initializes every gating variable (core Na/K/leak and additional channels)
    to its infinite-time steady-state value at *initial_voltage*.

    Args:
        neuron: The conductance-based neuron model.
        initial_voltage: Initial membrane voltage in mV.
        ca_i: Initial intracellular Ca²⁺ concentration in mM.

    Returns:
        Dict mapping each gating variable name to its steady-state value.
    """
    state: dict[str, float] = {}
    for gv in neuron.all_gating_variables:
        a = gv.alpha(initial_voltage, ca_i)
        b = gv.beta(initial_voltage, ca_i)
        state[gv.name] = a / (a + b)
    return state


def _gating_derivatives(
    neuron: "Neuron",
    V: float,
    gating_state: dict[str, float],
    ca_i: float = 0.0,
) -> tuple[dict[str, float], float]:
    """Compute derivatives for all gating variables at a prescribed voltage.

    Used in voltage-clamp mode where V is held constant and only the gating
    variables evolve.  Also computes the Ca²⁺ concentration derivative when
    calcium dynamics are active.

    Args:
        neuron: The conductance-based neuron model.
        V: Membrane voltage in mV.
        gating_state: Current gating state mapping variable name → value.
        ca_i: Current intracellular Ca²⁺ concentration in mM.

    Returns:
        Tuple of (derivs, dca_i) where derivs maps each gating variable name
        to its dx/dt and dca_i is 0.0 when no calcium_dynamics are configured.
    """
    phi = neuron.q10_factor
    derivs: dict[str, float] = {}
    if neuron.calcium_dynamics is not None:
        i_ca_total = 0.0
        for ch in neuron.channels:
            if ch.carries_calcium:
                i_ca_total += ch.compute_current(V, gating_state, neuron, ca_i=ca_i)
            for gv in ch.gating_variables:
                x = gating_state[gv.name]
                derivs[gv.name] = phi * (
                    gv.alpha(V, ca_i) * (1 - x) - gv.beta(V, ca_i) * x
                )
        dca_i = neuron.calcium_dynamics.derivative(i_ca_total, ca_i)
    else:
        for gv in neuron.all_gating_variables:
            x = gating_state[gv.name]
            derivs[gv.name] = phi * (gv.alpha(V, ca_i) * (1 - x) - gv.beta(V, ca_i) * x)
        dca_i = 0.0
    return derivs, dca_i


def _hh_derivatives(
    neuron: "Neuron",
    V: float,
    gating_state: dict[str, float],
    I_ext: float,
    ca_i: float,
) -> tuple[float, dict[str, float], float]:
    """Compute HH ODE derivatives for the current-clamp system.

    Computes dV/dt by summing currents from all channels (core + additional),
    then delegates to :func:`_gating_derivatives` for the gating and Ca²⁺ ODEs.

    Args:
        neuron: The conductance-based neuron model.
        V: Membrane voltage in mV.
        gating_state: Current gating state mapping variable name → value.
        I_ext: External current in µA/cm².
        ca_i: Current intracellular Ca²⁺ concentration in mM.

    Returns:
        Tuple of (dV, derivs, dca_i) where dV is dV/dt in mV/ms, derivs maps
        each gating variable name to its derivative, and dca_i is 0.0 when no
        calcium_dynamics are configured.
    """
    I_total = 0.0
    for ch in neuron.channels:
        I_total += ch.compute_current(V, gating_state, neuron, ca_i=ca_i)
    dV = (I_ext - I_total) / neuron.C_m
    derivs, dca_i = _gating_derivatives(neuron, V, gating_state, ca_i)
    return dV, derivs, dca_i


def _advance_state(
    state: dict[str, float],
    derivs: dict[str, float],
    dt: float,
) -> dict[str, float]:
    """Advance gating state by a scaled derivative step.

    Args:
        state: Current gating state.
        derivs: Derivatives dict (same keys as state).
        dt: Scaled time step (may be a half-step for RK4 midpoints) in ms.

    Returns:
        New gating state with each value advanced by dt * deriv[key].
    """
    return {k: state[k] + dt * derivs[k] for k in state}


def _default_initial_ca_i(neuron: "Neuron", *, use_ca_init: bool) -> float:
    """Return the default intracellular Ca²⁺ when none is given.

    With Ca²⁺ dynamics this is the dynamics' ``ca_rest``, or ``ca_init`` when
    requested and set, as current-clamp runs do.  Without dynamics, Ca²⁺ is
    held at the neuron's ``Ca_in``, the same concentration its equilibrium
    and static reversal potentials use, so Ca²⁺ channels see a physiological
    E_Ca.  Voltage-clamp runs use :func:`_voltage_clamp_initial_ca_i`
    instead.

    Args:
        neuron: The conductance-based neuron model.
        use_ca_init: Whether to prefer ``calcium_dynamics.ca_init`` over
            ``ca_rest`` when it is set.

    Returns:
        Intracellular Ca²⁺ concentration in mM.
    """
    cd = neuron.calcium_dynamics
    if cd is None:
        return neuron.Ca_in
    if use_ca_init and cd.ca_init is not None:
        return cd.ca_init
    return cd.ca_rest


def _steady_state_calcium(neuron: "Neuron", V: float) -> float:
    """Find the intracellular Ca²⁺ at which the calcium ODE rests at voltage V.

    Solves ``ca_i = ca_rest − α_ca · I_Ca(V, ca_i) · τ_ca``, floored at the
    lowest concentration the Nernst potential accepts.  More Ca²⁺ inside
    lowers E_Ca and so reduces the inward current that loads the cell.  Unless
    a Ca²⁺ channel has a Ca²⁺-dependent gate, the right-hand side therefore
    falls as ``ca_i`` rises and the solution is unique.

    Args:
        neuron: A conductance-based neuron model with Ca²⁺ dynamics.
        V: Membrane voltage in mV.

    Returns:
        The steady-state Ca²⁺ concentration in mM.
    """
    cd = neuron.calcium_dynamics
    assert cd is not None

    def excess(ca_i: float) -> float:
        """Return how far ca_i lies above the level its own current sustains.

        Args:
            ca_i: Trial intracellular Ca²⁺ concentration in mM.

        Returns:
            ``ca_i`` minus the right-hand side of the balance, in mM.
        """
        gating_state = _initialize_gating_variables(neuron, V, ca_i)
        i_ca = sum(
            ch.compute_current(V, gating_state, neuron, ca_i=ca_i)
            for ch in neuron.channels
            if ch.carries_calcium
        )
        return ca_i - max(cd.ca_rest - cd.alpha_ca * i_ca * cd.tau_ca, _CA_NERNST_FLOOR)

    low = _CA_NERNST_FLOOR
    high = low - excess(low)
    if high <= low:
        return low
    # A Ca²⁺-activated gate on a Ca²⁺ channel can raise the right-hand side
    # with ca_i, so widen the bracket until it holds the solution.
    while excess(high) < 0.0:
        high *= 2.0
    return brentq(excess, low, high, xtol=1e-15, rtol=1e-12)


def _voltage_clamp_initial_ca_i(neuron: "Neuron", v_command: float) -> float:
    """Return the starting intracellular Ca²⁺ for a voltage-clamp run.

    A voltage-clamp run starts as if the cell had been held at its first
    command voltage long enough to settle: the gates sit at steady state
    there, and so does Ca²⁺, at the fixed point of the Ca²⁺ ODE with the
    voltage held.  Gates and Ca²⁺ then start together at rest and the holding
    segment is flat.  ``calcium_dynamics.ca_init`` describes the cell at
    ``v_rest`` in current clamp and does not apply here.

    Args:
        neuron: The conductance-based neuron model.
        v_command: The first command voltage in mV.

    Returns:
        Intracellular Ca²⁺ concentration in mM: the fixed point at
        ``v_command``, ``calcium_dynamics.ca_rest`` when no channel carries
        Ca²⁺, or ``neuron.Ca_in`` without Ca²⁺ dynamics.
    """
    cd = neuron.calcium_dynamics
    if cd is None:
        return neuron.Ca_in
    if not any(ch.carries_calcium for ch in neuron.channels):
        return cd.ca_rest
    return _steady_state_calcium(neuron, v_command)


def _clip_state(state: dict[str, float]) -> dict[str, float]:
    """Clip all gating variable values to [0, 1].

    Args:
        state: Gating state to clip.

    Returns:
        New dict with all values clipped to [0, 1].
    """
    return {k: max(0.0, min(1.0, v)) for k, v in state.items()}


def _precompute_rate_tables(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
) -> tuple[dict[str, np.ndarray | None], dict[str, np.ndarray | None]]:
    """Precompute per-gate alpha/beta arrays over the voltage-clamp protocol.

    For each gating variable whose alpha and beta both report
    ``uses_calcium = False`` (see :attr:`~neuroclamp.rates.Rate.uses_calcium`), builds
    arrays ``alpha[i] = phi * gv.alpha(V[i])`` and ``beta[i] = phi * gv.beta(V[i])``
    — with ``phi = neuron.q10_factor`` folded in so the hot loop needs no extra
    multiplication.  Gating variables with any Ca²⁺-dependent rate store
    ``None`` in both dicts and must be evaluated scalar-wise on the fly.

    Args:
        neuron: The conductance-based neuron model.
        voltage_protocol: Prescribed voltage array for the run in mV.

    Returns:
        Tuple ``(alpha_tables, beta_tables)``.  Each dict maps gating-variable
        name to a 1-D ``float64`` array (same length as *voltage_protocol*) or
        ``None`` when that rate is Ca²⁺-dependent.
    """
    phi = neuron.q10_factor
    alpha_tables: dict[str, np.ndarray | None] = {}
    beta_tables: dict[str, np.ndarray | None] = {}
    for gv in neuron.all_gating_variables:
        if not gv.alpha.uses_calcium and not gv.beta.uses_calcium:
            alpha_fn = gv.alpha
            beta_fn = gv.beta
            alpha_vec = np.vectorize(
                lambda v, fn=alpha_fn: fn(v, 0.0), otypes=[np.float64]
            )
            beta_vec = np.vectorize(
                lambda v, fn=beta_fn: fn(v, 0.0), otypes=[np.float64]
            )
            alpha_tables[gv.name] = phi * alpha_vec(voltage_protocol)
            beta_tables[gv.name] = phi * beta_vec(voltage_protocol)
        else:
            alpha_tables[gv.name] = None
            beta_tables[gv.name] = None
    return alpha_tables, beta_tables


def _gating_derivatives_tabled(
    neuron: "Neuron",
    V: float,
    gating_state: dict[str, float],
    ca_i: float,
    alpha_tables: dict[str, np.ndarray | None],
    beta_tables: dict[str, np.ndarray | None],
    step_idx: int,
) -> tuple[dict[str, float], float]:
    """Compute gating derivatives using precomputed rate tables where possible.

    Used in voltage-clamp mode: V is prescribed so all four RK4 sub-steps share
    a single ``step_idx``.  Tabled values already have ``q10_factor`` folded in.
    Gating variables whose table entry is ``None`` (Ca²⁺-dependent rates) fall
    through to a scalar call with ``q10_factor`` re-applied.

    Args:
        neuron: The conductance-based neuron model.
        V: Prescribed membrane voltage in mV.
        gating_state: Current gating state mapping variable name → value.
        ca_i: Current intracellular Ca²⁺ concentration in mM.
        alpha_tables: Per-gate alpha arrays (or None when Ca-dependent).
        beta_tables: Per-gate beta arrays (or None when Ca-dependent).
        step_idx: Index into the tables for the current protocol step.

    Returns:
        Tuple of (derivs, dca_i) — same shape as :func:`_gating_derivatives`.
    """
    derivs: dict[str, float] = {}
    phi = neuron.q10_factor
    if neuron.calcium_dynamics is not None:
        i_ca_total = 0.0
        for ch in neuron.channels:
            if ch.carries_calcium:
                i_ca_total += ch.compute_current(V, gating_state, neuron, ca_i=ca_i)
            for gv in ch.gating_variables:
                x = gating_state[gv.name]
                a_tbl = alpha_tables[gv.name]
                b_tbl = beta_tables[gv.name]
                if a_tbl is None or b_tbl is None:
                    a = phi * gv.alpha(V, ca_i)
                    b = phi * gv.beta(V, ca_i)
                else:
                    a = a_tbl[step_idx]
                    b = b_tbl[step_idx]
                derivs[gv.name] = a * (1 - x) - b * x
        dca_i = neuron.calcium_dynamics.derivative(i_ca_total, ca_i)
    else:
        for gv in neuron.all_gating_variables:
            x = gating_state[gv.name]
            a_tbl = alpha_tables[gv.name]
            b_tbl = beta_tables[gv.name]
            if a_tbl is None or b_tbl is None:
                a = phi * gv.alpha(V, ca_i)
                b = phi * gv.beta(V, ca_i)
            else:
                a = a_tbl[step_idx]
                b = b_tbl[step_idx]
            derivs[gv.name] = a * (1 - x) - b * x
        dca_i = 0.0
    return derivs, dca_i


def _rk4_step_voltage_clamp(
    neuron: "Neuron",
    V: float,
    gating_state: dict[str, float],
    dt: float,
    ca_i: float,
    alpha_tables: dict[str, np.ndarray | None],
    beta_tables: dict[str, np.ndarray | None],
    step_idx: int,
) -> tuple[dict[str, float], float]:
    """Advance voltage-clamp gating variables by one RK4 step.

    Voltage is held constant at *V*; only the gating variables and optional
    Ca²⁺ concentration evolve.  Uses precomputed alpha/beta tables indexed by
    *step_idx* for V-only rates, falling back to scalar calls for Ca²⁺-dependent
    rates (identified by ``None`` entries in *alpha_tables* / *beta_tables*).

    Args:
        neuron: The conductance-based neuron model.
        V: Prescribed membrane voltage in mV.
        gating_state: Current gating state mapping variable name → value.
        dt: Time step in milliseconds.
        ca_i: Current intracellular Ca²⁺ concentration in mM.
        alpha_tables: Per-gate alpha arrays (or None when Ca-dependent).
        beta_tables: Per-gate beta arrays (or None when Ca-dependent).
        step_idx: Index into the tables for the current protocol step.

    Returns:
        Tuple of (new_gating_state, new_ca_i) with gating variables clipped to
        [0, 1] and ca_i floored at 0.0.
    """
    d1, dca1 = _gating_derivatives_tabled(
        neuron, V, gating_state, ca_i, alpha_tables, beta_tables, step_idx
    )
    s2 = _advance_state(gating_state, d1, 0.5 * dt)
    d2, dca2 = _gating_derivatives_tabled(
        neuron,
        V,
        s2,
        ca_i + 0.5 * dt * dca1,
        alpha_tables,
        beta_tables,
        step_idx,
    )
    s3 = _advance_state(gating_state, d2, 0.5 * dt)
    d3, dca3 = _gating_derivatives_tabled(
        neuron,
        V,
        s3,
        ca_i + 0.5 * dt * dca2,
        alpha_tables,
        beta_tables,
        step_idx,
    )
    s4 = _advance_state(gating_state, d3, dt)
    d4, dca4 = _gating_derivatives_tabled(
        neuron, V, s4, ca_i + dt * dca3, alpha_tables, beta_tables, step_idx
    )
    new_state = _clip_state(
        {
            k: gating_state[k] + (dt / 6.0) * (d1[k] + 2 * d2[k] + 2 * d3[k] + d4[k])
            for k in gating_state
        }
    )
    new_ca = max(0.0, ca_i + (dt / 6.0) * (dca1 + 2 * dca2 + 2 * dca3 + dca4))
    return new_state, new_ca


def _rk4_step_current_clamp(
    neuron: "Neuron",
    V: float,
    gating_state: dict[str, float],
    I_ext: float,
    dt: float,
    ca_i: float,
) -> tuple[float, dict[str, float], float]:
    """Advance the current-clamp state by one RK4 step.

    Both the membrane voltage and the gating variables evolve together.

    Args:
        neuron: The conductance-based neuron model.
        V: Membrane voltage in mV.
        gating_state: Current gating state mapping variable name → value.
        I_ext: External current in µA/cm², held constant over the step.
        dt: Time step in milliseconds.
        ca_i: Current intracellular Ca²⁺ concentration in mM.

    Returns:
        Tuple of (new_V, new_gating_state, new_ca_i) with gating variables
        clipped to [0, 1] and ca_i floored at 0.0.
    """
    dV1, d1, dca1 = _hh_derivatives(neuron, V, gating_state, I_ext, ca_i)
    s2 = _advance_state(gating_state, d1, 0.5 * dt)
    dV2, d2, dca2 = _hh_derivatives(
        neuron, _clamp_v(V + 0.5 * dt * dV1), s2, I_ext, ca_i + 0.5 * dt * dca1
    )
    s3 = _advance_state(gating_state, d2, 0.5 * dt)
    dV3, d3, dca3 = _hh_derivatives(
        neuron, _clamp_v(V + 0.5 * dt * dV2), s3, I_ext, ca_i + 0.5 * dt * dca2
    )
    s4 = _advance_state(gating_state, d3, dt)
    dV4, d4, dca4 = _hh_derivatives(
        neuron, _clamp_v(V + dt * dV3), s4, I_ext, ca_i + dt * dca3
    )
    V_new = _clamp_v(V + (dt / 6.0) * (dV1 + 2 * dV2 + 2 * dV3 + dV4))
    new_state = _clip_state(
        {
            k: gating_state[k] + (dt / 6.0) * (d1[k] + 2 * d2[k] + 2 * d3[k] + d4[k])
            for k in gating_state
        }
    )
    new_ca = max(0.0, ca_i + (dt / 6.0) * (dca1 + 2 * dca2 + 2 * dca3 + dca4))
    return V_new, new_state, new_ca


def _simulate_voltage_clamp_core(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
    gating_state: dict[str, float],
    ca_i: float,
) -> SimulationResult:
    """Run the voltage clamp simulation loop given pre-initialized state.

    This is the shared implementation called by both :func:`simulate_voltage_clamp`
    (steady-state initialization) and :func:`simulate_voltage_clamp_from_state`
    (caller-provided initialization).

    Args:
        neuron: The conductance-based neuron model to simulate.
        voltage_protocol: Voltage values in mV to clamp the membrane at for each
            time step. Must be non-empty and finite.
        gating_state: Initial gating variable values, keyed by variable name.
            Mutated during the simulation; callers should pass a copy if needed.
        ca_i: Initial intracellular Ca²⁺ concentration in mM.

    Returns:
        Structured array with one element per time step and a ``"time"`` field.
    """
    num_time_steps = len(voltage_protocol)

    duration_ms = (num_time_steps - 1) / SIM_SAMPLING_FREQ * 1000.0
    logger.debug(
        "simulate_voltage_clamp: start — %d steps, %.2f ms, %d channels",
        num_time_steps,
        duration_ms,
        len(neuron.channels),
    )

    time_step, time_array = _setup_simulation(num_time_steps, SIM_SAMPLING_FREQ)

    ch_current_arrs: dict[str, np.ndarray] = {
        ch.name: np.empty(num_time_steps) for ch in neuron.channels
    }
    I_total = np.empty(num_time_steps)

    gating_arrs: dict[str, np.ndarray] = {
        gv.name: np.empty(num_time_steps) for gv in neuron.all_gating_variables
    }

    ca_arr: np.ndarray | None = (
        np.empty(num_time_steps) if neuron.calcium_dynamics is not None else None
    )

    # Record initial state. Callers must pass a gating_state whose keys exactly
    # match the neuron's gating variables; any mismatch (e.g. stale keys from a
    # neuron switch mid-iteration) is a programming error. Fail loudly rather
    # than leaving index 0 uninitialized or silently dropping values.
    if set(gating_state.keys()) != set(gating_arrs.keys()):
        raise ValueError(
            "gating_state keys do not match the neuron's gating variables: "
            f"got {sorted(gating_state.keys())}, "
            f"expected {sorted(gating_arrs.keys())}"
        )
    for gv_name, val in gating_state.items():
        gating_arrs[gv_name][0] = val

    if ca_arr is not None:
        ca_arr[0] = ca_i

    # Compute initial currents
    V0 = voltage_protocol[0]
    ch_currents_0 = [
        ch.compute_current(V0, gating_state, neuron, ca_i=ca_i)
        for ch in neuron.channels
    ]
    for ch, i_ch in zip(neuron.channels, ch_currents_0):
        ch_current_arrs[ch.name][0] = i_ch
    I_total[0] = sum(ch_currents_0)

    # Precompute alpha/beta tables once — V is prescribed so V-only gates
    # can be evaluated in one pass before the loop instead of 4× per step
    # inside it (once per RK4 sub-step). Ca²⁺-dependent gates stay scalar.
    alpha_tables, beta_tables = _precompute_rate_tables(neuron, voltage_protocol)

    # Main simulation loop
    for i in range(1, num_time_steps):
        V = voltage_protocol[i]

        gating_state, ca_i = _rk4_step_voltage_clamp(
            neuron, V, gating_state, time_step, ca_i, alpha_tables, beta_tables, i
        )

        for gv_name, val in gating_state.items():
            gating_arrs[gv_name][i] = val

        if ca_arr is not None:
            ca_arr[i] = ca_i

        ch_currents_i = [
            ch.compute_current(V, gating_state, neuron, ca_i=ca_i)
            for ch in neuron.channels
        ]
        for ch, i_ch in zip(neuron.channels, ch_currents_i):
            ch_current_arrs[ch.name][i] = i_ch
        I_total[i] = sum(ch_currents_i)

    # Assemble output structured array
    fields: list[tuple[str, type]] = [("time", np.float64), ("voltage", np.float64)]
    for ch in neuron.channels:
        fields.append((ch.current_name, np.float64))
    fields.append(("Itotal", np.float64))
    for gv in neuron.all_gating_variables:
        fields.append((gv.name, np.float64))
    if ca_arr is not None:
        fields.append(("ca_i", np.float64))

    results = np.empty(num_time_steps, dtype=np.dtype(fields))
    results["time"] = time_array
    results["voltage"] = voltage_protocol
    results["Itotal"] = I_total
    for ch in neuron.channels:
        results[ch.current_name] = ch_current_arrs[ch.name]
    for gv in neuron.all_gating_variables:
        results[gv.name] = gating_arrs[gv.name]
    if ca_arr is not None:
        results["ca_i"] = ca_arr

    logger.debug("simulate_voltage_clamp: complete — %d steps", num_time_steps)
    return cast("SimulationResult", results)


def _simulate_current_clamp_core(
    neuron: "Neuron",
    current_external: np.ndarray,
    initial_V: float,
    gating_state: dict[str, float],
    ca_i: float,
) -> SimulationResult:
    """Run the current clamp simulation loop given pre-initialized state.

    This is the shared implementation called by both :func:`simulate_current_clamp`
    (steady-state initialization) and :func:`simulate_current_clamp_from_state`
    (caller-provided initialization).

    Args:
        neuron: The conductance-based neuron model to simulate.
        current_external: External current in µA/cm² waveform. Must be non-empty
            and finite.
        initial_V: Initial membrane voltage in mV.
        gating_state: Initial gating variable values, keyed by variable name.
            Mutated during the simulation; callers should pass a copy if needed.
        ca_i: Initial intracellular Ca²⁺ concentration in mM.

    Returns:
        Structured array with one element per time step and a ``"time"`` field.
    """
    num_time_steps = len(current_external)

    duration_ms = (num_time_steps - 1) / SIM_SAMPLING_FREQ * 1000.0
    logger.debug(
        "simulate_current_clamp: start — %d steps, %.2f ms, %d channels",
        num_time_steps,
        duration_ms,
        len(neuron.channels),
    )

    time_step, time_array = _setup_simulation(num_time_steps, SIM_SAMPLING_FREQ)

    V_arr = np.empty(num_time_steps)
    V_arr[0] = initial_V

    ch_current_arrs: dict[str, np.ndarray] = {
        ch.name: np.empty(num_time_steps) for ch in neuron.channels
    }
    I_total = np.empty(num_time_steps)

    gating_arrs: dict[str, np.ndarray] = {
        gv.name: np.empty(num_time_steps) for gv in neuron.all_gating_variables
    }

    ca_arr: np.ndarray | None = (
        np.empty(num_time_steps) if neuron.calcium_dynamics is not None else None
    )

    # Record initial state. Same contract as _simulate_voltage_clamp_core:
    # gating_state keys must match the neuron's gating variables exactly.
    if set(gating_state.keys()) != set(gating_arrs.keys()):
        raise ValueError(
            "gating_state keys do not match the neuron's gating variables: "
            f"got {sorted(gating_state.keys())}, "
            f"expected {sorted(gating_arrs.keys())}"
        )
    for gv_name, val in gating_state.items():
        gating_arrs[gv_name][0] = val

    if ca_arr is not None:
        ca_arr[0] = ca_i

    # Compute initial currents
    ch_currents_0 = [
        ch.compute_current(initial_V, gating_state, neuron, ca_i=ca_i)
        for ch in neuron.channels
    ]
    for ch, i_ch in zip(neuron.channels, ch_currents_0):
        ch_current_arrs[ch.name][0] = i_ch
    I_total[0] = sum(ch_currents_0)

    # Main simulation loop
    for i in range(1, num_time_steps):
        V = V_arr[i - 1]

        V_new, gating_state, ca_i = _rk4_step_current_clamp(
            neuron,
            V,
            gating_state,
            current_external[i - 1],
            time_step,
            ca_i,
        )

        V_arr[i] = V_new
        for gv_name, val in gating_state.items():
            gating_arrs[gv_name][i] = val
        if ca_arr is not None:
            ca_arr[i] = ca_i

        ch_currents_i = [
            ch.compute_current(V_new, gating_state, neuron, ca_i=ca_i)
            for ch in neuron.channels
        ]
        for ch, i_ch in zip(neuron.channels, ch_currents_i):
            ch_current_arrs[ch.name][i] = i_ch
        I_total[i] = sum(ch_currents_i)

    # Assemble output structured array
    fields: list[tuple[str, type]] = [("time", np.float64), ("voltage", np.float64)]
    for ch in neuron.channels:
        fields.append((ch.current_name, np.float64))
    fields.append(("Itotal", np.float64))
    for gv in neuron.all_gating_variables:
        fields.append((gv.name, np.float64))
    if ca_arr is not None:
        fields.append(("ca_i", np.float64))

    results = np.empty(num_time_steps, dtype=np.dtype(fields))
    results["time"] = time_array
    results["voltage"] = V_arr
    for ch in neuron.channels:
        results[ch.current_name] = ch_current_arrs[ch.name]
    results["Itotal"] = I_total
    for gv in neuron.all_gating_variables:
        results[gv.name] = gating_arrs[gv.name]
    if ca_arr is not None:
        results["ca_i"] = ca_arr

    logger.debug("simulate_current_clamp: complete — %d steps", num_time_steps)
    return cast("SimulationResult", results)


def simulate_voltage_clamp(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
    *,
    backend: Backend = "auto",
) -> SimulationResult:
    """Simulate a voltage clamp experiment using the conductance-based neuron model.

    In a voltage clamp experiment, the membrane potential is held at specified
    values and the current required to maintain those voltages is measured. This
    function simulates this process by computing the ionic currents that would
    flow at each voltage step in the protocol.

    The simulation always uses :data:`SIM_SAMPLING_FREQ` (40 kHz, dt = 0.025 ms)
    as the integration time step.

    All ion channels — core (INa, IK, INaL, IKL) and additional — are handled via a
    single unified loop. The result includes a field named after each channel
    for every channel and a field for every gating variable.

    When the neuron has ``calcium_dynamics`` configured, a ``ca_i`` field
    containing intracellular Ca²⁺ concentration in mM is included.

    The run starts as if the cell had been held at the first command voltage
    long enough to settle: every gating variable starts at its steady state
    there, and intracellular Ca²⁺ starts at the level where its dynamics rest
    with the voltage held, so the holding segment is flat.  Without Ca²⁺
    dynamics, Ca²⁺ is held at ``neuron.Ca_in``.  ``calcium_dynamics.ca_init``
    applies to current clamp only.

    Args:
        neuron: The conductance-based neuron model to simulate.
        voltage_protocol: Voltage values in mV to clamp the membrane at for each
            time step. The length of the array determines the simulation duration.
        backend: ``"auto"`` (default), ``"rust"`` or ``"python"``.  The Rust
            backend runs the same integrator compiled, much faster; it needs
            every gate to be built from the rate expressions in
            :mod:`neuroclamp.rates`.  Both give the same result to within
            rounding.  ``"auto"`` uses Rust when the neuron can be compiled
            and Python otherwise, such as for a gate that wraps a plain
            function in :class:`~neuroclamp.rates.VoltageOnlyFn`.

    Returns:
        Structured array with one element per time step. Field ``"time"`` holds
        the time axis in milliseconds. Remaining fields: ``"voltage"``,
        per-channel current fields, ``"Itotal"``, gating variable fields, and
        optionally ``"ca_i"``.

    Raises:
        ValueError: If ``voltage_protocol`` is empty or not finite, or
            ``backend`` is not a known backend.
        TypeError: With ``backend="rust"``, if a gate's rate cannot be
            compiled (for example a :class:`~neuroclamp.rates.VoltageOnlyFn`).
    """
    _check_voltage_protocol(voltage_protocol)
    engine = resolve_backend(neuron, backend)
    v0 = float(voltage_protocol[0])
    ca_i = _voltage_clamp_initial_ca_i(neuron, v0)
    gating_state = _initialize_gating_variables(neuron, v0, ca_i)
    return _run_voltage_clamp(neuron, voltage_protocol, gating_state, ca_i, engine)


def _check_current_external(current_external: np.ndarray) -> None:
    """Reject an empty or non-finite injected-current waveform.

    Args:
        current_external: External current in µA/cm².

    Raises:
        ValueError: If the waveform is empty or contains NaN or Inf.
    """
    if len(current_external) == 0:
        raise ValueError("current_external must not be empty.")
    if not np.all(np.isfinite(current_external)):
        raise ValueError("current_external must not contain NaN or Inf values.")


def _check_voltage_protocol(voltage_protocol: np.ndarray) -> None:
    """Reject an empty or non-finite voltage protocol.

    Args:
        voltage_protocol: Prescribed voltage in mV.

    Raises:
        ValueError: If the protocol is empty or contains NaN or Inf.
    """
    if len(voltage_protocol) == 0:
        raise ValueError("voltage_protocol must not be empty.")
    if not np.all(np.isfinite(voltage_protocol)):
        raise ValueError("voltage_protocol must not contain NaN or Inf values.")


def _run_voltage_clamp(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
    gating_state: dict[str, float],
    ca_i: float,
    engine: _Engine,
) -> SimulationResult:
    """Run a voltage-clamp simulation on the chosen backend.

    Args:
        neuron: The conductance-based neuron model to simulate.
        voltage_protocol: Prescribed voltage in mV, already validated.
        gating_state: Initial gating variable values; the Python backend
            mutates it.
        ca_i: Initial intracellular Ca²⁺ concentration in mM.
        engine: ``"python"`` or ``"rust"``.

    Returns:
        Structured array with one element per time step.
    """
    if engine == "rust":
        # Imported here: the Rust path imports _spec, which imports this module.
        from ._rust_backend import simulate_voltage_clamp_rust

        return simulate_voltage_clamp_rust(neuron, voltage_protocol, gating_state, ca_i)
    return _simulate_voltage_clamp_core(neuron, voltage_protocol, gating_state, ca_i)


def resolve_backend(
    neuron: "Neuron", backend: str = "auto"
) -> Literal["python", "rust"]:
    """Return the backend a simulation of *neuron* runs on.

    This is how every simulation function interprets its ``backend``
    argument, so it answers "which backend will ``"auto"`` use for this
    neuron?" without running a simulation.

    ``"auto"`` picks the Rust backend when the compiled core is available and
    the neuron can be lowered to a model spec (every gate built from the rate
    expressions in :mod:`neuroclamp.rates`), and the Python backend otherwise,
    for example for a gate that wraps a plain function in
    :class:`~neuroclamp.rates.VoltageOnlyFn`.

    Args:
        neuron: The neuron to be simulated.
        backend: The requested backend: ``"python"``, ``"rust"`` or
            ``"auto"`` (default).  An explicit backend is returned unchanged.

    Returns:
        ``"python"`` or ``"rust"``.

    Raises:
        ValueError: If ``backend`` is not ``"python"``, ``"rust"`` or
            ``"auto"``.
    """
    if backend == "python" or backend == "rust":
        return backend
    if backend != "auto":
        raise ValueError(
            f"backend must be 'python', 'rust' or 'auto', got {backend!r}."
        )
    try:
        from . import _core  # noqa: F401
    except ImportError:
        logger.debug("backend='auto': compiled core unavailable; using Python.")
        return "python"
    # Imported here: _spec imports this module.
    from ._spec import UnloweredRateError, lower

    try:
        lower(neuron)
    except (UnloweredRateError, ValueError) as exc:
        logger.debug("backend='auto': using Python (%s).", exc)
        return "python"
    return "rust"


def _run_current_clamp(
    neuron: "Neuron",
    current_external: np.ndarray,
    initial_V: float,
    gating_state: dict[str, float],
    ca_i: float,
    engine: _Engine,
) -> SimulationResult:
    """Run a current-clamp simulation on the chosen backend.

    Args:
        neuron: The conductance-based neuron model to simulate.
        current_external: External current in µA/cm², already validated.
        initial_V: Initial membrane voltage in mV.
        gating_state: Initial gating variable values; the Python backend
            mutates it.
        ca_i: Initial intracellular Ca²⁺ concentration in mM.
        engine: ``"python"`` or ``"rust"``.

    Returns:
        Structured array with one element per time step.
    """
    if engine == "rust":
        # Imported here: the Rust path imports _spec, which imports this module.
        from ._rust_backend import simulate_current_clamp_rust

        return simulate_current_clamp_rust(
            neuron, current_external, initial_V, gating_state, ca_i
        )
    return _simulate_current_clamp_core(
        neuron, current_external, initial_V, gating_state, ca_i
    )


def simulate_current_clamp(
    neuron: "Neuron",
    current_external: np.ndarray,
    *,
    backend: Backend = "auto",
) -> SimulationResult:
    """Simulate a current clamp experiment using the conductance-based neuron model.

    In a current clamp experiment, current is injected into the cell membrane and
    the resulting voltage changes are recorded. This function simulates this process
    by computing the membrane voltage over time in response to the specified
    external current.

    The simulation always uses :data:`SIM_SAMPLING_FREQ` (40 kHz, dt = 0.025 ms)
    as the integration time step.

    All ion channels — core (INa, IK, INaL, IKL) and additional — are handled via a
    single unified loop. The result includes a field named after each channel
    for every channel (including core channels) and ``"Itotal"``.

    When the neuron has ``calcium_dynamics`` configured, a ``ca_i`` field
    containing intracellular Ca²⁺ concentration in mM is included.

    The run starts at ``neuron.v_rest`` with every gating variable at its
    steady state for that voltage, and intracellular Ca²⁺ at the dynamics'
    ``ca_init`` (or ``ca_rest`` when it is unset).  Without Ca²⁺ dynamics,
    Ca²⁺ is held at ``neuron.Ca_in``.

    Args:
        neuron: The conductance-based neuron model to simulate.
        current_external: External current in µA/cm² for a time-varying current
            waveform. The length of the array determines the simulation duration.
        backend: ``"auto"`` (default), ``"rust"`` or ``"python"``.  The Rust
            backend runs the same integrator compiled, much faster; it needs
            every gate to be built from the rate expressions in
            :mod:`neuroclamp.rates`.  Both give the same result to within
            rounding.  ``"auto"`` uses Rust when the neuron can be compiled
            and Python otherwise, such as for a gate that wraps a plain
            function in :class:`~neuroclamp.rates.VoltageOnlyFn`.

    Returns:
        Structured array with one element per time step. Field ``"time"`` holds
        the time axis in milliseconds. Remaining fields: ``"voltage"``,
        per-channel current fields, ``"Itotal"``, gating variable fields, and
        optionally ``"ca_i"``.

    Raises:
        ValueError: If ``current_external`` is empty or not finite, or
            ``backend`` is not a known backend.
        TypeError: With ``backend="rust"``, if a gate's rate cannot be
            compiled (for example a :class:`~neuroclamp.rates.VoltageOnlyFn`).
    """
    _check_current_external(current_external)
    engine = resolve_backend(neuron, backend)
    ca_i = _default_initial_ca_i(neuron, use_ca_init=True)
    gating_state = _initialize_gating_variables(neuron, neuron.v_rest, ca_i)
    return _run_current_clamp(
        neuron, current_external, neuron.v_rest, gating_state, ca_i, engine
    )


def simulate_voltage_clamp_from_state(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
    initial_gating_state: dict[str, float],
    initial_ca_i: float | None = None,
    *,
    backend: Backend = "auto",
) -> SimulationResult:
    """Simulate a voltage clamp experiment starting from an explicit gating state.

    Identical to :func:`simulate_voltage_clamp` except the initial gating
    variables and Ca²⁺ concentration are provided by the caller rather than
    initialized to steady-state at the first protocol voltage.  This is used
    by continuous simulation mode to carry neuron state across loop iterations.

    Args:
        neuron: The conductance-based neuron model to simulate.
        voltage_protocol: Voltage values in mV to clamp the membrane at for
            each time step.
        initial_gating_state: Gating variable values at the start of the run,
            keyed by variable name (e.g. ``{"m": 0.05, "h": 0.6, "n": 0.3}``).
        initial_ca_i: Initial intracellular Ca²⁺ concentration in mM.  When
            ``None``, the value :func:`simulate_voltage_clamp` starts from:
            the level where the Ca²⁺ dynamics rest at the first command
            voltage, or ``neuron.Ca_in`` without dynamics.
        backend: ``"auto"`` (default), ``"rust"`` or ``"python"``; see
            :func:`simulate_voltage_clamp`.

    Returns:
        Structured array with the same fields as :func:`simulate_voltage_clamp`.

    Raises:
        ValueError: If ``voltage_protocol`` is empty or not finite, ``backend``
            is not a known backend, or ``initial_gating_state`` does not have
            exactly the neuron's gate names.
        TypeError: With ``backend="rust"``, if a gate's rate cannot be
            compiled.
    """
    _check_voltage_protocol(voltage_protocol)
    engine = resolve_backend(neuron, backend)

    num_time_steps = len(voltage_protocol)
    duration_ms = (num_time_steps - 1) / SIM_SAMPLING_FREQ * 1000.0
    logger.debug(
        "simulate_voltage_clamp_from_state: start — %d steps, %.2f ms, %d channels",
        num_time_steps,
        duration_ms,
        len(neuron.channels),
    )
    if initial_ca_i is None:
        initial_ca_i = _voltage_clamp_initial_ca_i(neuron, float(voltage_protocol[0]))
    result = _run_voltage_clamp(
        neuron, voltage_protocol, dict(initial_gating_state), initial_ca_i, engine
    )
    logger.debug(
        "simulate_voltage_clamp_from_state: complete — %d steps", num_time_steps
    )
    return result


def simulate_current_clamp_from_state(
    neuron: "Neuron",
    current_external: np.ndarray,
    initial_V: float,
    initial_gating_state: dict[str, float],
    initial_ca_i: float | None = None,
    *,
    backend: Backend = "auto",
) -> SimulationResult:
    """Simulate a current clamp experiment starting from an explicit neuron state.

    Identical to :func:`simulate_current_clamp` except the initial membrane
    voltage, gating variables, and Ca²⁺ concentration are provided by the
    caller rather than initialized from ``neuron.v_rest``.  This is used by
    continuous simulation mode to carry neuron state across loop iterations.

    Args:
        neuron: The conductance-based neuron model to simulate.
        current_external: External current in µA/cm² for a time-varying current
            waveform.
        initial_V: Initial membrane voltage in mV.
        initial_gating_state: Gating variable values at the start of the run,
            keyed by variable name (e.g. ``{"m": 0.05, "h": 0.6, "n": 0.3}``).
        initial_ca_i: Initial intracellular Ca²⁺ concentration in mM.  When
            ``None``, the value :func:`simulate_current_clamp` starts from:
            ``calcium_dynamics.ca_init`` (or ``ca_rest``), or ``neuron.Ca_in``
            without dynamics.
        backend: ``"auto"`` (default), ``"rust"`` or ``"python"``; see
            :func:`simulate_current_clamp`.

    Returns:
        Structured array with the same fields as :func:`simulate_current_clamp`.

    Raises:
        ValueError: If ``current_external`` is empty or not finite, ``backend``
            is not a known backend, or ``initial_gating_state`` does not have
            exactly the neuron's gate names.
        TypeError: With ``backend="rust"``, if a gate's rate cannot be
            compiled.
    """
    _check_current_external(current_external)
    engine = resolve_backend(neuron, backend)

    num_time_steps = len(current_external)
    duration_ms = (num_time_steps - 1) / SIM_SAMPLING_FREQ * 1000.0
    logger.debug(
        "simulate_current_clamp_from_state: start — %d steps, %.2f ms, %d channels",
        num_time_steps,
        duration_ms,
        len(neuron.channels),
    )
    if initial_ca_i is None:
        initial_ca_i = _default_initial_ca_i(neuron, use_ca_init=True)
    result = _run_current_clamp(
        neuron,
        current_external,
        initial_V,
        dict(initial_gating_state),
        initial_ca_i,
        engine,
    )
    logger.debug(
        "simulate_current_clamp_from_state: complete — %d steps", num_time_steps
    )
    return result


def simulate_batch(
    neuron: "Neuron",
    protocols: Iterable[np.ndarray],
    simulate_fn: Callable[
        ["Neuron", np.ndarray], SimulationResult
    ] = simulate_voltage_clamp,
    max_workers: int | None = None,
) -> Iterator[SimulationResult]:
    """Run any simulation function over many protocols on a thread pool.

    Each protocol runs independently, with fresh initial conditions, exactly
    as ``simulate_fn(neuron, protocol)`` would, on its own thread.  Results
    are yielded in protocol order as they complete, so callers can process
    them progressively.  The threads run in parallel because the compiled
    simulation core releases the GIL.  Nothing is pickled and worker
    processes are not started, so scripts need no ``if __name__ ==
    "__main__":`` guard and *simulate_fn* may be any callable.  For the two
    clamp runners, :func:`simulate_current_clamp_batch` and
    :func:`simulate_voltage_clamp_batch` do the same in one call to the
    compiled core.

    ``max_workers`` is checked when ``simulate_batch`` is called; the
    simulations start when the returned iterator is first advanced.  An empty
    *protocols* yields nothing.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Protocol arrays, each passed individually to
            *simulate_fn*: a sequence of 1-D arrays, which may differ in
            length, or a 2-D array with one protocol per row.
        simulate_fn: The simulation function to apply to each protocol.
            Defaults to :func:`simulate_voltage_clamp`.
        max_workers: Maximum number of threads.  ``None`` (default) uses the
            CPU count.

    Returns:
        An iterator over structured arrays in the same order as *protocols*,
        one per protocol.

    Raises:
        ValueError: If ``max_workers`` is less than 1.
    """
    _check_max_workers(max_workers)
    return _simulate_batch_threads(neuron, list(protocols), simulate_fn, max_workers)


def simulate_current_clamp_batch(
    neuron: "Neuron",
    protocols: Iterable[np.ndarray],
    max_workers: int | None = None,
    *,
    backend: Backend = "auto",
) -> Iterator[SimulationResult]:
    """Run a current-clamp protocol family, one sweep per protocol.

    Each sweep starts at rest, exactly as
    ``simulate_current_clamp(neuron, protocol, backend=backend)`` would, and
    the results are yielded in protocol order.

    On the Rust backend (what the default ``"auto"`` picks for any neuron
    that can be compiled), the whole family runs in one call to the compiled
    core, its sweeps in parallel on a thread pool, and the results are
    yielded once all sweeps have finished.  On the Python backend, the
    sweeps run on a process pool (see :func:`simulate_batch`) and results
    are yielded as they complete; it is typically tens of times slower.

    ``backend`` and ``max_workers`` are checked when the function is called;
    the simulations start when the returned iterator is first advanced.  An
    empty *protocols* yields nothing.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Injected current per time step in µA/cm²: a sequence of
            1-D arrays, which may differ in length, or a 2-D array with one
            sweep per row.
        max_workers: Maximum number of worker processes (Python backend) or
            threads (Rust backend).  ``None`` (default) uses the CPU count.
        backend: ``"auto"`` (default), ``"rust"`` or ``"python"``.  The Rust
            backend needs every gate to be built from the rate expressions in
            :mod:`neuroclamp.rates`; ``"auto"`` uses it when the neuron can be
            compiled and Python otherwise.

    Returns:
        An iterator over structured arrays in the same order as *protocols*,
        one per sweep, each as :func:`simulate_current_clamp` returns.

    Raises:
        ValueError: At the call, if ``backend`` is not a known backend or
            ``max_workers`` is less than 1.  While iterating, if a protocol
            is empty or not finite.
        TypeError: While iterating, with ``backend="rust"``, if a gate's rate
            cannot be compiled.
    """
    engine = resolve_backend(neuron, backend)
    _check_max_workers(max_workers)
    sweeps = list(protocols)
    if engine == "rust":
        return _current_clamp_batch_rust(neuron, sweeps, max_workers)
    # Pin the backend: the runner's own default is "auto", which would run
    # each sweep on Rust inside the worker processes.
    python_run = functools.partial(simulate_current_clamp, backend="python")
    return _simulate_batch_pool(neuron, sweeps, python_run, max_workers)


def simulate_voltage_clamp_batch(
    neuron: "Neuron",
    protocols: Iterable[np.ndarray],
    max_workers: int | None = None,
    *,
    backend: Backend = "auto",
) -> Iterator[SimulationResult]:
    """Run a voltage-clamp protocol family, one sweep per protocol.

    Each sweep starts at steady state at its own first voltage, gates and
    intracellular Ca²⁺ alike, exactly as
    ``simulate_voltage_clamp(neuron, protocol, backend=backend)`` would, and
    the results are yielded in protocol order.

    On the Rust backend (what the default ``"auto"`` picks for any neuron
    that can be compiled), the whole family runs in one call to the compiled
    core, its sweeps in parallel on a thread pool, and the results are
    yielded once all sweeps have finished.  On the Python backend, the
    sweeps run on a process pool (see :func:`simulate_batch`) and results
    are yielded as they complete; it is typically tens of times slower.

    ``backend`` and ``max_workers`` are checked when the function is called;
    the simulations start when the returned iterator is first advanced.  An
    empty *protocols* yields nothing.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Command voltage per time step in mV: a sequence of 1-D
            arrays, which may differ in length, or a 2-D array with one sweep
            per row.
        max_workers: Maximum number of worker processes (Python backend) or
            threads (Rust backend).  ``None`` (default) uses the CPU count.
        backend: ``"auto"`` (default), ``"rust"`` or ``"python"``.  The Rust
            backend needs every gate to be built from the rate expressions in
            :mod:`neuroclamp.rates`; ``"auto"`` uses it when the neuron can be
            compiled and Python otherwise.

    Returns:
        An iterator over structured arrays in the same order as *protocols*,
        one per sweep, each as :func:`simulate_voltage_clamp` returns.

    Raises:
        ValueError: At the call, if ``backend`` is not a known backend or
            ``max_workers`` is less than 1.  While iterating, if a protocol
            is empty or not finite.
        TypeError: While iterating, with ``backend="rust"``, if a gate's rate
            cannot be compiled.
    """
    engine = resolve_backend(neuron, backend)
    _check_max_workers(max_workers)
    sweeps = list(protocols)
    if engine == "rust":
        return _voltage_clamp_batch_rust(neuron, sweeps, max_workers)
    # Pin the backend: the runner's own default is "auto", which would run
    # each sweep on Rust inside the worker processes.
    python_run = functools.partial(simulate_voltage_clamp, backend="python")
    return _simulate_batch_pool(neuron, sweeps, python_run, max_workers)


def _check_max_workers(max_workers: int | None) -> None:
    """Reject a worker count below 1.

    Args:
        max_workers: Requested number of worker processes or threads, or
            ``None`` for the CPU count.

    Raises:
        ValueError: If ``max_workers`` is less than 1.
    """
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers}.")


def _simulate_batch_threads(
    neuron: "Neuron",
    protocols: Sequence[np.ndarray],
    simulate_fn: Callable[["Neuron", np.ndarray], SimulationResult],
    max_workers: int | None,
) -> Iterator[SimulationResult]:
    """Run a protocol family on a thread pool, yielding results in order.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: One protocol array per sweep.
        simulate_fn: The simulation function to apply to each protocol.
        max_workers: Maximum number of threads; ``None`` uses the CPU count.

    Yields:
        One structured array per protocol, in order.
    """
    if not protocols:
        return
    with ThreadPoolExecutor(max_workers=max_workers or os.cpu_count()) as executor:
        futures = [
            executor.submit(simulate_fn, neuron, protocol) for protocol in protocols
        ]
        for future in futures:
            yield future.result()


def _simulate_batch_pool(
    neuron: "Neuron",
    protocols: Sequence[np.ndarray],
    simulate_fn: Callable[["Neuron", np.ndarray], SimulationResult],
    max_workers: int | None,
) -> Iterator[SimulationResult]:
    """Run a protocol family on a process pool, yielding results in order.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: One protocol array per sweep.
        simulate_fn: The simulation function to apply to each protocol.
        max_workers: Maximum number of worker processes; ``None`` uses the
            CPU count.

    Yields:
        One structured array per protocol, in order.
    """
    if not protocols:
        return
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(simulate_fn, neuron, protocol) for protocol in protocols
        ]
        for future in futures:
            yield future.result()


def _current_clamp_batch_rust(
    neuron: "Neuron",
    protocols: Sequence[np.ndarray],
    max_workers: int | None,
) -> Iterator[SimulationResult]:
    """Run a current-clamp family on the Rust core, every sweep from rest.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Injected current per time step, one array per sweep.
        max_workers: Number of threads to run the sweeps on; ``None`` uses
            one per CPU core.

    Yields:
        One structured array per sweep, in order, once all have finished.

    Raises:
        ValueError: If a protocol is empty or not finite.
    """
    if not protocols:
        return
    # Imported here: the Rust path imports _spec, which imports this module.
    from ._rust_backend import simulate_current_clamp_batch_rust

    for protocol in protocols:
        _check_current_external(protocol)
    ca_i = _default_initial_ca_i(neuron, use_ca_init=True)
    gating_state = _initialize_gating_variables(neuron, neuron.v_rest, ca_i)
    yield from simulate_current_clamp_batch_rust(
        neuron, protocols, neuron.v_rest, gating_state, ca_i, max_workers
    )


def _voltage_clamp_batch_rust(
    neuron: "Neuron",
    protocols: Sequence[np.ndarray],
    max_workers: int | None,
) -> Iterator[SimulationResult]:
    """Run a voltage-clamp family on the Rust core.

    Each sweep starts at steady state at its own first voltage, gates and
    intracellular Ca²⁺ alike.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Command voltage per time step, one array per sweep.
        max_workers: Number of threads to run the sweeps on; ``None`` uses
            one per CPU core.

    Yields:
        One structured array per sweep, in order, once all have finished.

    Raises:
        ValueError: If a protocol is empty or not finite.
    """
    if not protocols:
        return
    # Imported here: the Rust path imports _spec, which imports this module.
    from ._rust_backend import simulate_voltage_clamp_batch_rust

    for protocol in protocols:
        _check_voltage_protocol(protocol)
    # Sweeps of a family often share their first voltage, so solve the
    # starting Ca²⁺ once per distinct voltage.
    first_voltages = [float(protocol[0]) for protocol in protocols]
    ca_by_v = {v: _voltage_clamp_initial_ca_i(neuron, v) for v in set(first_voltages)}
    ca_is = [ca_by_v[v] for v in first_voltages]
    gating_states = [
        _initialize_gating_variables(neuron, v, ca_i)
        for v, ca_i in zip(first_voltages, ca_is, strict=True)
    ]
    yield from simulate_voltage_clamp_batch_rust(
        neuron, protocols, gating_states, ca_is, max_workers
    )
