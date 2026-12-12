"""Equilibrium analysis utilities for conductance-based neuron models.

Provides tools for computing the true zero-current resting potential of a
neuron, accounting for the actual Nernst-derived reversal potentials and
steady-state gating variables.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from .channels import _CA_NERNST_FLOOR
from .clamp_simulations import _hh_derivatives, _initialize_gating_variables

if TYPE_CHECKING:
    from .neuron import Neuron


def _total_ionic_current(neuron: "Neuron", V: float, ca_i: float) -> float:
    """Compute the total ionic current at voltage V with steady-state gating.

    For each gating variable, the steady-state value is computed as
    ``alpha(V) / (alpha(V) + beta(V))``.  The current is then the sum of
    ``ch.compute_current(V, gating_state, neuron)`` across all channels.

    Args:
        neuron: The conductance-based neuron model.
        V: Membrane voltage in mV.
        ca_i: Intracellular Ca²⁺ concentration in mM used when evaluating
            calcium-dependent gating variables.

    Returns:
        Total ionic current in µA/cm².
    """
    gating_state: dict[str, float] = {}
    for gv in neuron.all_gating_variables:
        a = gv.alpha(V, ca_i)
        b = gv.beta(V, ca_i)
        gating_state[gv.name] = a / (a + b)
    return sum(
        ch.compute_current(V, gating_state, neuron, ca_i=ca_i) for ch in neuron.channels
    )


def find_zero_current_voltage(
    neuron: "Neuron",
    v_min: float = -100.0,
    v_max: float = -20.0,
    tol: float = 1e-6,
    ca_i: float | None = None,
) -> float:
    """Find the membrane voltage where total ionic current is zero.

    Uses Brent's method to locate the voltage at which the sum of all ionic
    currents (with gating variables held at their steady-state values) is
    zero.  This is the true zero-current resting potential — the voltage
    the neuron will settle to when no external current is injected.

    *ca_i* is the intracellular Ca²⁺ concentration used for
    calcium-dependent gating variables and the Ca²⁺ reversal potential.
    When *ca_i* is ``None`` (the default) it is the concentration
    :func:`~neuroclamp.simulate_current_clamp` starts from: the dynamics'
    ``ca_rest``, or ``neuron.Ca_in`` (held constant) without Ca²⁺ dynamics.
    Pass an explicit value (e.g. from
    :func:`find_coupled_equilibrium`) when you need to evaluate the
    zero-current voltage at a specific Ca²⁺ concentration.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound of the voltage search range in mV.  Must bracket
            the root together with *v_max*.
        v_max: Upper bound of the voltage search range in mV.
        tol: Convergence tolerance in mV.
        ca_i: Intracellular Ca²⁺ concentration in mM to use when evaluating
            calcium-dependent gating variables and E_Ca.  ``None`` defaults
            to ``neuron.calcium_dynamics.ca_rest``, or to ``neuron.Ca_in``
            if no calcium dynamics are configured.

    Returns:
        Voltage in mV at which total ionic current is zero.

    Raises:
        ValueError: If *v_min* and *v_max* do not bracket a sign change in
            the ionic-current function, or if *v_min* >= *v_max*.
    """
    if v_min >= v_max:
        raise ValueError(f"v_min ({v_min}) must be less than v_max ({v_max}).")

    _ca_i: float = (
        ca_i
        if ca_i is not None
        else (
            neuron.calcium_dynamics.ca_rest
            if neuron.calcium_dynamics is not None
            else neuron.Ca_in
        )
    )

    f_min = _total_ionic_current(neuron, v_min, _ca_i)
    f_max = _total_ionic_current(neuron, v_max, _ca_i)

    if f_min * f_max > 0:
        raise ValueError(
            f"v_min={v_min} mV (I={f_min:.4f}) and v_max={v_max} mV "
            f"(I={f_max:.4f}) do not bracket a root.  Adjust the search "
            "range or verify that the neuron has a stable resting point."
        )

    return brentq(
        lambda V: _total_ionic_current(neuron, V, _ca_i),
        v_min,
        v_max,
        xtol=tol,
    )


def find_coupled_equilibrium(
    neuron: "Neuron",
    v_min: float = -100.0,
    v_max: float = -20.0,
    tol: float = 1e-6,
    max_iter: int = 50,
) -> tuple[float, float]:
    """Find the coupled (V_ss, ca_i_ss) equilibrium for a neuron.

    For neurons without calcium dynamics, Ca²⁺ is held at ``neuron.Ca_in``,
    so this is :func:`find_zero_current_voltage` at that concentration and
    returns ``(V_ss, neuron.Ca_in)``.

    For neurons *with* calcium dynamics, uses fixed-point iteration to
    simultaneously satisfy:

    * **Voltage equilibrium**: total ionic current is zero at *V_ss* (with
      gating variables at their steady-state values for that voltage and
      Ca²⁺ concentration).
    * **Calcium equilibrium**: the calcium ODE is at rest —
      ``ca_i_ss = ca_rest − α_ca · I_Ca(V_ss, ca_i_ss) · τ_ca``.

    Because the Ca²⁺ reversal potential depends on ``ca_i`` (dynamic E_Ca),
    the two equilibrium conditions are coupled: the resting ``ca_i`` shifts
    E_Ca, which shifts the zero-current voltage, which changes the Ca²⁺
    window current, which shifts ``ca_i`` again.  Iteration typically
    converges in fewer than ten steps for physiological parameters.

    The returned ``(V_ss, ca_i_ss)`` pair is the correct starting point for
    :func:`~neuroclamp.simulate_current_clamp` so that the simulation does
    not drift when no external current is applied.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound for the voltage root search in mV.
        v_max: Upper bound for the voltage root search in mV.
        tol: Convergence tolerance: iteration stops when both
            ``|V_new − V_old| < tol`` and ``|ca_i_new − ca_i_old| < 1e-10``.
        max_iter: Maximum number of fixed-point iterations before giving up.
            If reached without satisfying *tol*, a :class:`RuntimeWarning` is
            emitted and the last iterate is returned — calibrating preset
            constants against a non-converged value will produce silent drift,
            so callers should treat the warning as a failure.

    Returns:
        ``(V_ss, ca_i_ss)`` — equilibrium membrane voltage in mV and
        equilibrium intracellular Ca²⁺ concentration in mM.

    Raises:
        ValueError: Propagated from :func:`find_zero_current_voltage` if the
            search range does not bracket a root.

    Warns:
        RuntimeWarning: If *max_iter* iterations elapse without convergence.
    """
    solution = _solve_coupled_equilibrium(neuron, v_min, v_max, tol, max_iter)
    if not solution.converged:
        warnings.warn(
            f"find_coupled_equilibrium did not converge after {max_iter} "
            f"iterations (last step: ΔV={solution.last_dv:.2e} mV, "
            f"Δca_i={solution.last_dca:.2e} mM); returning the last iterate.  "
            "Increase max_iter or investigate whether the neuron has a stable "
            "resting point.",
            RuntimeWarning,
            stacklevel=2,
        )
    return solution.v, solution.ca_i


@dataclass(frozen=True)
class _CoupledSolution:
    """Result of the coupled (V, Ca²⁺) fixed-point search.

    Attributes:
        v: Last voltage iterate in mV.
        ca_i: Last intracellular Ca²⁺ iterate in mM.
        converged: Whether both iterates settled within tolerance.
        last_dv: Size of the last voltage step in mV.
        last_dca: Size of the last Ca²⁺ step in mM.
    """

    v: float
    ca_i: float
    converged: bool
    last_dv: float
    last_dca: float


def _solve_coupled_equilibrium(
    neuron: "Neuron",
    v_min: float = -100.0,
    v_max: float = -20.0,
    tol: float = 1e-6,
    max_iter: int = 50,
) -> _CoupledSolution:
    """Run the coupled (V, Ca²⁺) fixed-point search without warning.

    The search behind :func:`find_coupled_equilibrium`, which reports
    non-convergence in the result instead of as a warning, so that a caller
    can act on it without capturing warnings process-wide.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound for the voltage root search in mV.
        v_max: Upper bound for the voltage root search in mV.
        tol: Voltage convergence tolerance in mV.
        max_iter: Maximum number of fixed-point iterations.

    Returns:
        The last iterate and whether it converged.

    Raises:
        ValueError: Propagated from :func:`find_zero_current_voltage` if the
            search range does not bracket a root.
    """
    if neuron.calcium_dynamics is None:
        ca_i_fixed = neuron.Ca_in
        V_fixed = find_zero_current_voltage(neuron, v_min, v_max, tol, ca_i=ca_i_fixed)
        return _CoupledSolution(V_fixed, ca_i_fixed, True, 0.0, 0.0)
    cd = neuron.calcium_dynamics
    ca_i: float = cd.ca_rest
    V_ss: float = find_zero_current_voltage(neuron, v_min, v_max, tol, ca_i=ca_i)
    dV: float = float("inf")
    dca: float = float("inf")

    for _ in range(max_iter):
        gating_state: dict[str, float] = {}
        for gv in neuron.all_gating_variables:
            a = gv.alpha(V_ss, ca_i)
            b = gv.beta(V_ss, ca_i)
            gating_state[gv.name] = a / (a + b)

        i_ca: float = sum(
            ch.compute_current(V_ss, gating_state, neuron, ca_i=ca_i)
            for ch in neuron.channels
            if ch.carries_calcium
        )
        ca_i_new = max(cd.ca_rest - cd.alpha_ca * i_ca * cd.tau_ca, _CA_NERNST_FLOOR)
        V_ss_new = find_zero_current_voltage(neuron, v_min, v_max, tol, ca_i=ca_i_new)

        dV = abs(V_ss_new - V_ss)
        dca = abs(ca_i_new - ca_i)
        if dV < tol and dca < 1e-10:
            return _CoupledSolution(V_ss_new, ca_i_new, True, dV, dca)

        V_ss, ca_i = V_ss_new, ca_i_new

    return _CoupledSolution(V_ss, ca_i, False, dV, dca)


def is_stable_equilibrium(neuron: "Neuron", v: float, ca_i: float) -> bool:
    """Return whether an equilibrium of the current-clamp system is stable.

    Linearizes the full current-clamp ODE (membrane voltage, every gating
    variable and, with Ca²⁺ dynamics, intracellular Ca²⁺) with no injected
    current around the point where every gate sits at its steady state for
    *v* and *ca_i*, and reports whether every eigenvalue of the Jacobian has
    a negative real part.  A stable equilibrium is a true resting potential:
    a cell started there stays there.  An unstable one is the zero-current
    point of a spontaneously active cell (a pacemaker), which fires away
    from it.

    The Jacobian is built by central differences, with a step of ``1e-6``
    times the size of each state variable (at least ``1e-6`` for voltage and
    gates).  An eigenvalue with a real part of exactly zero counts as
    unstable; there is no tolerance.

    The point is assumed to be an equilibrium, such as the pair returned by
    :func:`find_coupled_equilibrium`; at any other point the answer describes
    the local linearization only.

    Args:
        neuron: The conductance-based neuron model.
        v: Equilibrium membrane voltage in mV.
        ca_i: Equilibrium intracellular Ca²⁺ concentration in mM.  Without
            Ca²⁺ dynamics it is held fixed and is not a state variable.

    Returns:
        ``True`` if every eigenvalue of the Jacobian has a negative real part.

    Example:
        ```python
        v_ss, ca_ss = find_coupled_equilibrium(neuron)
        if is_stable_equilibrium(neuron, v_ss, ca_ss):
            ...  # the cell rests at v_ss
        ```
    """
    gates_ss = _initialize_gating_variables(neuron, v, ca_i)
    gate_names = list(gates_ss)
    has_ca = neuron.calcium_dynamics is not None
    x0 = np.array(
        [v] + [gates_ss[name] for name in gate_names] + ([ca_i] if has_ca else [])
    )

    def rhs(x: np.ndarray) -> np.ndarray:
        """Return the time derivative of the packed state vector.

        Args:
            x: State vector: voltage, then each gate, then Ca²⁺ if dynamic.

        Returns:
            The derivative of each component, in the same order.
        """
        gates = {name: float(x[1 + i]) for i, name in enumerate(gate_names)}
        ca = float(x[-1]) if has_ca else ca_i
        dV, dgates, dca = _hh_derivatives(neuron, float(x[0]), gates, 0.0, ca)
        return np.array(
            [dV] + [dgates[name] for name in gate_names] + ([dca] if has_ca else [])
        )

    n = x0.size
    jac = np.empty((n, n))
    for j in range(n):
        floor = _CA_NERNST_FLOOR if has_ca and j == n - 1 else 1.0
        h = 1e-6 * max(abs(x0[j]), floor)
        step = np.zeros(n)
        step[j] = h
        jac[:, j] = (rhs(x0 + step) - rhs(x0 - step)) / (2.0 * h)
    return bool(np.max(np.linalg.eigvals(jac).real) < 0.0)
