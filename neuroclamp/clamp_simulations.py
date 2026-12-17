"""Clamp simulation functions for the conductance-based neuron model.

This module contains functions for voltage clamp and current clamp experiments
that can be performed on :class:`~neuroclamp.Neuron` objects.

Time stepping runs in the compiled core, ``neuroclamp._core``.  This module
validates inputs, sets the initial state (steady-state gates, and the Ca²⁺
level of a settled cell), calls the core through :mod:`neuroclamp._rust_backend`,
and holds the model-evaluation helpers that
:mod:`neuroclamp.equilibrium` uses to evaluate the model directly in Python.

Both clamp modes use a unified gating-state dictionary that covers every
channel.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from ._rust_backend import simulate_current_clamp_rust, simulate_voltage_clamp_rust
from .channels.base import _CA_NERNST_FLOOR

if TYPE_CHECKING:
    from typing import Any

    from .neuron import Neuron

    class _StructuredDtype:
        """Dtype stub for structured arrays — ``names`` is always set."""

        names: tuple[str, ...]

    class SimulationResult(np.ndarray[Any, Any]):
        """A NumPy structured array with named dtype fields.

        Each element represents one time step. The shape is ``(n_steps,)`` for
        one sweep and ``(n_sweeps, n_steps)`` for a family of sweeps, where
        ``result[i]`` is sweep ``i``. In both clamp modes the fields
        are, in order, ``"time"``, ``"voltage"``, per-channel currents (e.g.
        ``"INa"``, ``"IK"``), ``"Itotal"``, gating variables, and optionally
        ``"ca_i"``.
        """

        dtype: _StructuredDtype  # type: ignore[assignment]

else:
    SimulationResult = np.ndarray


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

    Evaluates the gating equations, and the Ca²⁺ equation when calcium dynamics
    are active, at a given voltage.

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


@dataclass(frozen=True)
class ClampState:
    """The state of a neuron at one instant, to start a simulation from.

    Attributes:
        V: Membrane voltage in mV.  Voltage clamp ignores it, because the
            command sets the voltage.
        gating: Gating variable values keyed by variable name (e.g.
            ``{"m": 0.05, "h": 0.6, "n": 0.3}``), one for every gate of the
            neuron.
        ca_i: Intracellular Ca²⁺ concentration in mM.  ``None`` starts from the
            level the clamp mode uses without an explicit state.
    """

    V: float
    gating: Mapping[str, float]
    ca_i: float | None = None


def final_state(result: SimulationResult, neuron: "Neuron") -> ClampState:
    """Read the state at the last time step of one sweep.

    Passing it as ``initial_state`` to the next simulation carries the neuron's
    state across runs.

    Args:
        result: One simulated sweep, of shape ``(n_steps,)``.  For a family of
            sweeps, pass one of its rows, such as ``result[-1]``.
        neuron: The neuron that was simulated.

    Returns:
        The voltage, gating variables, and Ca²⁺ concentration at the last step.
        Without Ca²⁺ dynamics the concentration is ``neuron.Ca_in``.

    Raises:
        ValueError: If ``result`` is not one-dimensional.
    """
    if result.ndim != 1:
        raise ValueError(
            f"result must be one sweep, got shape {result.shape}; pass one row."
        )
    last = result[-1]
    ca_i = last["ca_i"] if neuron.calcium_dynamics is not None else neuron.Ca_in
    return ClampState(
        V=float(last["voltage"]),
        gating={g.name: float(last[g.name]) for g in neuron.all_gating_variables},
        ca_i=float(ca_i),
    )


def simulate_voltage_clamp(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
    *,
    initial_state: ClampState | None = None,
    max_threads: int | None = None,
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

    A 2-D protocol is a family of independent sweeps, one per row, which run in
    parallel on the compiled core's thread pool.

    Without ``initial_state``, each sweep starts as if the cell had been held at
    its first command voltage long enough to settle: every gating variable
    starts at its steady state there, and intracellular Ca²⁺ starts at the level
    where its dynamics rest with the voltage held, so the holding segment is
    flat.  Without Ca²⁺ dynamics, Ca²⁺ is held at ``neuron.Ca_in``.
    ``calcium_dynamics.ca_init`` applies to current clamp only.

    Args:
        neuron: The conductance-based neuron model to simulate.
        voltage_protocol: Command voltage in mV for each time step, of shape
            ``(n_steps,)`` for one sweep or ``(n_sweeps, n_steps)`` for a
            family.
        initial_state: State every sweep starts from.  Its ``V`` is ignored.
        max_threads: Maximum number of threads.  ``None`` (default) uses one
            thread per CPU core.

    Returns:
        Structured array of the same shape as ``voltage_protocol``. Field
        ``"time"`` holds the time axis in milliseconds. Remaining fields:
        ``"voltage"``, per-channel current fields, ``"Itotal"``, gating variable
        fields, and optionally ``"ca_i"``.

    Raises:
        ValueError: If ``voltage_protocol`` is empty, not finite, or not 1-D or
            2-D, if ``max_threads`` is less than 1, if ``initial_state`` does
            not have exactly the neuron's gate names or holds NaN or Inf, if
            two channels share a gate name, or if a channel parameter is not
            finite.
        TypeError: If a gate's rate is not built from the expression forms in
            :mod:`neuroclamp.rates`; the message names the channel and gate.
    """
    protocol = _check_stimulus("voltage_protocol", voltage_protocol, max_threads)
    if initial_state is not None:
        _check_initial_state(initial_state, check_voltage=False)
    sweeps = np.atleast_2d(protocol)
    first_voltages = [float(v) for v in sweeps[:, 0]]
    if initial_state is not None and initial_state.ca_i is not None:
        ca_is = [initial_state.ca_i] * len(sweeps)
    else:
        # Sweeps of a family often share their first voltage, so solve the
        # starting Ca²⁺ once per distinct voltage.
        ca_by_v = {
            v: _voltage_clamp_initial_ca_i(neuron, v) for v in set(first_voltages)
        }
        ca_is = [ca_by_v[v] for v in first_voltages]
    if initial_state is None:
        gating_states = [
            _initialize_gating_variables(neuron, v, ca_i)
            for v, ca_i in zip(first_voltages, ca_is, strict=True)
        ]
    else:
        gating_states = [initial_state.gating] * len(sweeps)
    result = simulate_voltage_clamp_rust(
        neuron, sweeps, gating_states, ca_is, max_threads
    )
    return result if protocol.ndim == 2 else result[0]


def simulate_current_clamp(
    neuron: "Neuron",
    current_external: np.ndarray,
    *,
    initial_state: ClampState | None = None,
    max_threads: int | None = None,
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

    A 2-D stimulus is a family of independent sweeps, one per row, which run in
    parallel on the compiled core's thread pool.

    Without ``initial_state``, every sweep starts at ``neuron.v_rest`` with
    every gating variable at its steady state for that voltage, and
    intracellular Ca²⁺ at the dynamics' ``ca_init`` (or ``ca_rest`` when it is
    unset).  Without Ca²⁺ dynamics, Ca²⁺ is held at ``neuron.Ca_in``.

    Args:
        neuron: The conductance-based neuron model to simulate.
        current_external: Injected current in µA/cm² for each time step, of
            shape ``(n_steps,)`` for one sweep or ``(n_sweeps, n_steps)`` for a
            family.
        initial_state: State every sweep starts from.
        max_threads: Maximum number of threads.  ``None`` (default) uses one
            thread per CPU core.

    Returns:
        Structured array of the same shape as ``current_external``. Field
        ``"time"`` holds the time axis in milliseconds. Remaining fields:
        ``"voltage"``, per-channel current fields, ``"Itotal"``, gating variable
        fields, and optionally ``"ca_i"``.

    Raises:
        ValueError: If ``current_external`` is empty, not finite, or not 1-D or
            2-D, if ``max_threads`` is less than 1, if ``initial_state`` does
            not have exactly the neuron's gate names or holds NaN or Inf, if
            two channels share a gate name, or if a channel parameter is not
            finite.
        TypeError: If a gate's rate is not built from the expression forms in
            :mod:`neuroclamp.rates`; the message names the channel and gate.
    """
    current = _check_stimulus("current_external", current_external, max_threads)
    if initial_state is not None:
        _check_initial_state(initial_state, check_voltage=True)
    if initial_state is None:
        v0 = neuron.v_rest
        ca_i = _default_initial_ca_i(neuron, use_ca_init=True)
        gating_state = _initialize_gating_variables(neuron, v0, ca_i)
    else:
        v0 = initial_state.V
        ca_i = (
            _default_initial_ca_i(neuron, use_ca_init=True)
            if initial_state.ca_i is None
            else initial_state.ca_i
        )
        gating_state = initial_state.gating
    result = simulate_current_clamp_rust(
        neuron, np.atleast_2d(current), v0, gating_state, ca_i, max_threads
    )
    return result if current.ndim == 2 else result[0]


def _check_stimulus(
    name: str, stimulus: np.ndarray, max_threads: int | None
) -> np.ndarray:
    """Validate a stimulus and thread cap and return the stimulus as floats.

    Args:
        name: Argument name of the stimulus, for error messages.
        stimulus: Injected current or command voltage.
        max_threads: Requested number of threads, or ``None`` for one per CPU
            core.

    Returns:
        The stimulus as a float64 array.

    Raises:
        ValueError: If ``max_threads`` is less than 1, or the stimulus is not
            a 1-D or 2-D array of numbers (a list of sweeps of different
            lengths is not), is empty, or contains NaN or Inf.
    """
    if max_threads is not None and max_threads < 1:
        raise ValueError(f"max_threads must be at least 1, got {max_threads}.")
    try:
        array = np.asarray(stimulus, dtype=np.float64)
    except ValueError as error:
        raise ValueError(
            f"{name} must be a 1-D or 2-D array of numbers, and the sweeps of "
            "a 2-D stimulus must all have the same length. Run sweeps of "
            "different lengths with one call each."
        ) from error
    if array.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must not contain NaN or Inf values.")
    return array


def _check_initial_state(initial_state: ClampState, *, check_voltage: bool) -> None:
    """Reject a starting state that holds NaN or Inf.

    Args:
        initial_state: State the simulation starts from.
        check_voltage: Whether to check ``V``.  Voltage clamp ignores it, so
            only current clamp checks it.

    Raises:
        ValueError: If ``V`` (when checked), ``ca_i`` or a gating value is
            NaN or Inf.
    """
    if check_voltage and not math.isfinite(initial_state.V):
        raise ValueError(f"initial_state.V must be finite, got {initial_state.V}.")
    if initial_state.ca_i is not None and not math.isfinite(initial_state.ca_i):
        raise ValueError(
            f"initial_state.ca_i must be finite, got {initial_state.ca_i}."
        )
    bad = sorted(
        name for name, value in initial_state.gating.items() if not math.isfinite(value)
    )
    if bad:
        raise ValueError(f"initial_state.gating values must be finite: {bad}.")
