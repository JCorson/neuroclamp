"""Equilibrium analysis utilities for conductance-based neuron models.

Provides tools for computing the true zero-current resting potential of a
neuron, accounting for the actual Nernst-derived reversal potentials and
steady-state gating variables.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from .channels import _CA_NERNST_FLOOR
from .clamp_simulations import (
    _default_initial_ca_i,
    _hh_derivatives,
    _initialize_gating_variables,
    _steady_state_calcium,
)

if TYPE_CHECKING:
    from .neuron import Neuron


def _total_ionic_current(neuron: "Neuron", V: float, ca_i: float) -> float:
    """Compute the total ionic current at voltage V with steady-state gating.

    The current is the sum of ``ch.compute_current(V, gating_state, neuron)``
    across all channels, with every gating variable at its steady state.

    Args:
        neuron: The conductance-based neuron model.
        V: Membrane voltage in mV.
        ca_i: Intracellular Ca²⁺ concentration in mM used when evaluating
            calcium-dependent gating variables.

    Returns:
        Total ionic current in µA/cm².
    """
    gating_state = _initialize_gating_variables(neuron, V, ca_i)
    return sum(
        ch.compute_current(V, gating_state, neuron, ca_i=ca_i) for ch in neuron.channels
    )


def _check_range(v_min: float, v_max: float) -> None:
    """Check that a voltage range is finite and not empty.

    Args:
        v_min: Lower bound of the range in mV.
        v_max: Upper bound of the range in mV.

    Raises:
        ValueError: If either bound is not finite, or *v_min* >= *v_max*.
    """
    if not (math.isfinite(v_min) and math.isfinite(v_max)):
        raise ValueError(f"v_min ({v_min}) and v_max ({v_max}) must be finite.")
    if v_min >= v_max:
        raise ValueError(f"v_min ({v_min}) must be less than v_max ({v_max}).")


def _check_bracket(
    current: Callable[[float], float], v_min: float, v_max: float
) -> None:
    """Check that a voltage range brackets a zero of the current.

    Args:
        current: Total ionic current in µA/cm² as a function of voltage in mV.
        v_min: Lower bound of the range in mV.
        v_max: Upper bound of the range in mV.

    Raises:
        ValueError: If either bound is not finite, if *v_min* >= *v_max*, or
            if the current has the same sign at both ends.
    """
    _check_range(v_min, v_max)

    f_min = current(v_min)
    f_max = current(v_max)

    if f_min * f_max > 0:
        raise ValueError(
            f"v_min={v_min} mV (I={f_min:.4f}) and v_max={v_max} mV "
            f"(I={f_max:.4f}) do not bracket a root.  Adjust the search "
            "range or verify that the neuron has a stable resting point."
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
    When *ca_i* is ``None`` (the default) it is the dynamics' ``ca_rest``, or
    ``neuron.Ca_in`` (held constant) without Ca²⁺ dynamics.  This ignores
    ``ca_init``, so it can differ from where
    :func:`~neuroclamp.simulate_current_clamp` starts a neuron that sets one.
    Pass an explicit value (e.g. from
    :func:`find_coupled_equilibrium`) when you need to evaluate the
    zero-current voltage at a specific Ca²⁺ concentration.

    When the range holds several zero-current voltages, Brent's method
    returns one of them, and which one depends on the range.  Use
    :func:`find_equilibria` to list them all, or
    :func:`find_resting_equilibrium` to pick the resting potential.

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
    _ca_i = (
        ca_i if ca_i is not None else _default_initial_ca_i(neuron, use_ca_init=False)
    )

    def current(V: float) -> float:
        """Return the total ionic current at V with Ca²⁺ held fixed.

        Args:
            V: Membrane voltage in mV.

        Returns:
            Total ionic current in µA/cm².
        """
        return _total_ionic_current(neuron, V, _ca_i)

    _check_bracket(current, v_min, v_max)
    return brentq(current, v_min, v_max, xtol=tol)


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

    For neurons *with* calcium dynamics, finds the voltage at which the total
    ionic current is zero with Ca²⁺ at its own steady state for that voltage,
    which satisfies both conditions at once:

    * **Voltage equilibrium**: total ionic current is zero at *V_ss* (with
      gating variables at their steady-state values for that voltage and
      Ca²⁺ concentration).
    * **Calcium equilibrium**: the calcium ODE is at rest —
      ``ca_i_ss = ca_rest − α_ca · I_Ca(V_ss, ca_i_ss) · τ_ca``.

    The conditions are coupled because the Ca²⁺ reversal potential depends on
    ``ca_i`` (dynamic E_Ca) and Ca²⁺-activated currents depend on it too.
    When the range holds several equilibria, one of them is returned, and
    which one depends on the range.  Use :func:`find_equilibria` to list them
    all, or :func:`find_resting_equilibrium` to pick the stable one nearest
    ``neuron.v_rest``.

    The returned ``(V_ss, ca_i_ss)`` pair is the correct starting point for
    :func:`~neuroclamp.simulate_current_clamp` so that the simulation does
    not drift when no external current is applied.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound for the voltage root search in mV.
        v_max: Upper bound for the voltage root search in mV.
        tol: Convergence tolerance of the voltage root search in mV.
        max_iter: Maximum number of root-search iterations before giving up.
            If reached without satisfying *tol*, a :class:`RuntimeWarning` is
            emitted and the last iterate is returned — calibrating preset
            constants against a non-converged value will produce silent drift,
            so callers should treat the warning as a failure.

    Returns:
        ``(V_ss, ca_i_ss)`` — equilibrium membrane voltage in mV and
        equilibrium intracellular Ca²⁺ concentration in mM.

    Raises:
        ValueError: If *v_min* and *v_max* do not bracket a root, or if
            *v_min* >= *v_max*.

    Warns:
        RuntimeWarning: If *max_iter* iterations elapse without convergence.
    """
    solution = _solve_coupled_equilibrium(neuron, v_min, v_max, tol, max_iter)
    if not solution.converged:
        warnings.warn(
            f"find_coupled_equilibrium did not converge after {max_iter} "
            f"iterations; returning the last iterate, {solution.v:.4f} mV.  "
            "Increase max_iter.",
            RuntimeWarning,
            stacklevel=2,
        )
    return solution.v, solution.ca_i


@dataclass(frozen=True)
class _CoupledSolution:
    """Result of the coupled (V, Ca²⁺) equilibrium search.

    Attributes:
        v: Equilibrium voltage in mV, or the last iterate if not converged.
        ca_i: Intracellular Ca²⁺ in mM at that voltage.
        converged: Whether the voltage search settled within tolerance.
    """

    v: float
    ca_i: float
    converged: bool


def _solve_coupled_equilibrium(
    neuron: "Neuron",
    v_min: float = -100.0,
    v_max: float = -20.0,
    tol: float = 1e-6,
    max_iter: int = 50,
) -> _CoupledSolution:
    """Run the coupled (V, Ca²⁺) equilibrium search without warning.

    The search behind :func:`find_coupled_equilibrium`, which reports
    non-convergence in the result instead of as a warning, so that a caller
    can act on it without capturing warnings process-wide.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound for the voltage root search in mV.
        v_max: Upper bound for the voltage root search in mV.
        tol: Voltage convergence tolerance in mV.
        max_iter: Maximum number of root-search iterations.

    Returns:
        The equilibrium and whether the search converged.

    Raises:
        ValueError: If *v_min* and *v_max* do not bracket a root, or if
            *v_min* >= *v_max*.
    """
    if neuron.calcium_dynamics is None:
        ca_i_fixed = neuron.Ca_in
        V_fixed = find_zero_current_voltage(neuron, v_min, v_max, tol, ca_i=ca_i_fixed)
        return _CoupledSolution(V_fixed, ca_i_fixed, True)

    current = _coupled_current(neuron)
    _check_bracket(current, v_min, v_max)
    v, result = brentq(
        current,
        v_min,
        v_max,
        xtol=tol,
        maxiter=max_iter,
        full_output=True,
        disp=False,
    )
    return _CoupledSolution(v, _steady_state_calcium(neuron, v), result.converged)


def _equilibrium_ca_i(neuron: "Neuron", v: float) -> float:
    """Return the intracellular Ca²⁺ at rest at a voltage.

    Args:
        neuron: The conductance-based neuron model.
        v: Membrane voltage in mV.

    Returns:
        The steady-state Ca²⁺ at *v* in mM with Ca²⁺ dynamics, otherwise
        ``neuron.Ca_in``, which is held fixed.
    """
    if neuron.calcium_dynamics is None:
        return neuron.Ca_in
    return _steady_state_calcium(neuron, v)


def _coupled_current(
    neuron: "Neuron", holding_current: float = 0.0
) -> Callable[[float], float]:
    """Return the net membrane current with Ca²⁺ at rest, as a function of V.

    The net current is the total ionic current minus the injected holding
    current.  A voltage where it is zero is an equilibrium of the whole
    current-clamp system: every gate and, with Ca²⁺ dynamics, Ca²⁺ itself
    sit at their steady state for that voltage.

    Args:
        neuron: The conductance-based neuron model.
        holding_current: Steady injected current in µA/cm².

    Returns:
        A function from membrane voltage in mV to net membrane current in
        µA/cm².
    """

    def current(V: float) -> float:
        """Return the net membrane current at V with Ca²⁺ at rest.

        Args:
            V: Membrane voltage in mV.

        Returns:
            Ionic current minus holding current in µA/cm².
        """
        ionic = _total_ionic_current(neuron, V, _equilibrium_ca_i(neuron, V))
        return ionic - holding_current

    return current


@dataclass(frozen=True)
class Equilibrium:
    """An equilibrium of the current-clamp system.

    Attributes:
        v: Membrane voltage in mV at which the total ionic current is zero, or
            equals the holding current when there is one.
        ca_i: Intracellular Ca²⁺ in mM at rest at *v*: the Ca²⁺ steady state
            with Ca²⁺ dynamics, otherwise ``neuron.Ca_in``.
        stable: Whether the equilibrium is stable, as reported by
            :func:`is_stable_equilibrium`.  A stable equilibrium is a
            resting potential; an unstable one is a point the cell moves
            away from, such as the zero-current point of a pacemaker.
    """

    v: float
    ca_i: float
    stable: bool


def find_equilibria(
    neuron: "Neuron",
    v_min: float = -100.0,
    v_max: float = -20.0,
    tol: float = 1e-6,
    step: float = 1.0,
    holding_current: float = 0.0,
) -> tuple[Equilibrium, ...]:
    """Find every equilibrium of a neuron in a voltage range.

    An equilibrium is a voltage at which the total ionic current is zero, or
    equals *holding_current*.  The current, with every gate and Ca²⁺ at its
    steady state (as in :func:`find_coupled_equilibrium`), is sampled on a grid
    spanning the range with a spacing of at most *step*.  Each grid interval over
    which the current changes sign is solved with Brent's method, and each
    root is checked with :func:`is_stable_equilibrium`.

    A cell can have several equilibria: the cortical pyramidal and thalamic
    relay presets each have three in the default range, of which only the
    most hyperpolarized one is stable.  Unlike
    :func:`find_coupled_equilibrium`, the result does not depend on where the
    range ends, as long as the range holds the equilibria.

    The scan finds a root only where the current changes sign between grid
    points.  It misses a root where the current touches zero without
    crossing it, and a pair of roots closer together than *step* (which
    occurs near the voltage where two equilibria merge as a parameter
    changes).  Reduce *step* to resolve such roots.  Intervals where the
    current is not finite are skipped.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound of the voltage range in mV.
        v_max: Upper bound of the voltage range in mV.
        tol: Convergence tolerance of each root in mV.
        step: Largest spacing of the scan grid in mV.
        holding_current: Steady injected current in µA/cm².  The equilibria are
            then the voltages at which the ionic current equals it.

    Returns:
        The equilibria in order of increasing voltage; empty if the current
        does not change sign in the range.

    Raises:
        ValueError: If *v_min*, *v_max* or *holding_current* is not finite, if
            *v_min* >= *v_max*, or if *step* is not positive.
        RuntimeError: If the root search in an interval does not converge.

    Example:
        ```python
        for eq in find_equilibria(neuron):
            print(f"{eq.v:.2f} mV", "stable" if eq.stable else "unstable")
        ```
    """
    _check_range(v_min, v_max)
    if not step > 0.0:
        raise ValueError(f"step ({step}) must be positive.")
    if not math.isfinite(holding_current):
        raise ValueError(f"holding_current ({holding_current}) must be finite.")

    current = _coupled_current(neuron, holding_current)
    n_intervals = max(1, math.ceil((v_max - v_min) / step))
    grid = np.linspace(v_min, v_max, n_intervals + 1)
    values = np.array([current(float(v)) for v in grid])

    # A grid point where the current is exactly zero is a root in its own
    # right, so the intervals it bounds are not solved again.  Signs are
    # compared directly rather than through the product of the ends, which
    # can underflow to -0.0; an interval with a non-finite end is skipped.
    lo, hi = values[:-1], values[1:]
    crossing = (
        np.isfinite(lo)
        & np.isfinite(hi)
        & (lo != 0.0)
        & (hi != 0.0)
        & (np.signbit(lo) != np.signbit(hi))
    )
    on_grid = [float(v) for v in grid[values == 0.0]]
    solved = [
        float(brentq(current, float(grid[i]), float(grid[i + 1]), xtol=tol))
        for i in np.flatnonzero(crossing)
    ]
    roots = sorted(on_grid + solved)

    equilibria = []
    for v in roots:
        ca_i = float(_equilibrium_ca_i(neuron, v))
        equilibria.append(Equilibrium(v, ca_i, is_stable_equilibrium(neuron, v, ca_i)))
    return tuple(equilibria)


def find_resting_equilibrium(
    neuron: "Neuron",
    v_min: float = -100.0,
    v_max: float = -20.0,
    tol: float = 1e-6,
    step: float = 1.0,
    holding_current: float = 0.0,
) -> Equilibrium:
    """Find the equilibrium that is the neuron's resting state.

    Lists the equilibria with :func:`find_equilibria` and picks the one
    nearest ``neuron.v_rest`` among the stable ones.  When none is stable, as
    for a pacemaker, it picks the one nearest ``neuron.v_rest`` among all of
    them, so the result can be unstable: check :attr:`Equilibrium.stable`
    before starting a simulation there.  When two are equally near, the more
    hyperpolarized one is picked.

    Args:
        neuron: The conductance-based neuron model.
        v_min: Lower bound of the voltage range in mV.
        v_max: Upper bound of the voltage range in mV.
        tol: Convergence tolerance of each root in mV.
        step: Largest spacing of the scan grid in mV; see
            :func:`find_equilibria`.
        holding_current: Steady injected current in µA/cm²; see
            :func:`find_equilibria`.

    Returns:
        The chosen equilibrium.

    Raises:
        ValueError: If the range holds no equilibrium, if *v_min*, *v_max* or
            *holding_current* is not finite, if *v_min* >= *v_max*, or if *step*
            is not positive.
        RuntimeError: If the root search in an interval does not converge.

    Example:
        ```python
        eq = find_resting_equilibrium(neuron)
        if eq.stable:
            neuron = replace(neuron, v_rest=eq.v)
        ```
    """
    equilibria = find_equilibria(neuron, v_min, v_max, tol, step, holding_current)
    if not equilibria:
        raise ValueError(
            f"The net membrane current does not change sign between "
            f"{v_min} and {v_max} mV, so there is no equilibrium in that range."
        )
    stable = [eq for eq in equilibria if eq.stable]
    candidates = stable or list(equilibria)
    return min(candidates, key=lambda eq: abs(eq.v - neuron.v_rest))


def is_stable_equilibrium(neuron: "Neuron", v: float, ca_i: float) -> bool:
    """Return whether an equilibrium of the current-clamp system is stable.

    Linearizes the full current-clamp ODE (membrane voltage, every gating variable and,
    with Ca²⁺ dynamics, intracellular Ca²⁺) around the point where every gate sits at
    its steady state for *v* and *ca_i*, and reports whether every eigenvalue of the
    Jacobian has a negative real part.  A stable equilibrium is a true resting
    potential: a cell started there stays there.  An unstable one is the zero-current
    point of a spontaneously active cell (a pacemaker), which fires away from it.

    The Jacobian is built by central differences, with a step of ``1e-6``
    times the size of each state variable (at least ``1e-6`` for voltage and
    gates).  An eigenvalue with a real part of exactly zero counts as
    unstable; there is no tolerance.

    A steady injected current shifts where the equilibria are but adds only a
    constant to dV/dt, so it does not enter the Jacobian and the answer also
    holds for an equilibrium under a holding current.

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
