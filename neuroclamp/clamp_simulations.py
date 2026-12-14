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

import logging
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from ._rust_backend import (
    simulate_current_clamp_batch_rust,
    simulate_current_clamp_rust,
    simulate_voltage_clamp_batch_rust,
    simulate_voltage_clamp_rust,
)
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


def simulate_voltage_clamp(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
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

    Returns:
        Structured array with one element per time step. Field ``"time"`` holds
        the time axis in milliseconds. Remaining fields: ``"voltage"``,
        per-channel current fields, ``"Itotal"``, gating variable fields, and
        optionally ``"ca_i"``.

    Raises:
        ValueError: If ``voltage_protocol`` is empty or not finite, if two
            channels share a gate name, or if a channel parameter is not
            finite.
        TypeError: If a gate's rate is not built from the expression forms in
            :mod:`neuroclamp.rates`; the message names the channel and gate.
    """
    _check_voltage_protocol(voltage_protocol)
    v0 = float(voltage_protocol[0])
    ca_i = _voltage_clamp_initial_ca_i(neuron, v0)
    gating_state = _initialize_gating_variables(neuron, v0, ca_i)
    return simulate_voltage_clamp_rust(neuron, voltage_protocol, gating_state, ca_i)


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


def simulate_current_clamp(
    neuron: "Neuron",
    current_external: np.ndarray,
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

    Returns:
        Structured array with one element per time step. Field ``"time"`` holds
        the time axis in milliseconds. Remaining fields: ``"voltage"``,
        per-channel current fields, ``"Itotal"``, gating variable fields, and
        optionally ``"ca_i"``.

    Raises:
        ValueError: If ``current_external`` is empty or not finite, if two
            channels share a gate name, or if a channel parameter is not
            finite.
        TypeError: If a gate's rate is not built from the expression forms in
            :mod:`neuroclamp.rates`; the message names the channel and gate.
    """
    _check_current_external(current_external)
    ca_i = _default_initial_ca_i(neuron, use_ca_init=True)
    gating_state = _initialize_gating_variables(neuron, neuron.v_rest, ca_i)
    return simulate_current_clamp_rust(
        neuron, current_external, neuron.v_rest, gating_state, ca_i
    )


def simulate_voltage_clamp_from_state(
    neuron: "Neuron",
    voltage_protocol: np.ndarray,
    initial_gating_state: dict[str, float],
    initial_ca_i: float | None = None,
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

    Returns:
        Structured array with the same fields as :func:`simulate_voltage_clamp`.

    Raises:
        ValueError: If ``voltage_protocol`` is empty or not finite,
            ``initial_gating_state`` does not have exactly the neuron's gate
            names, two channels share a gate name, or a channel parameter is
            not finite.
        TypeError: If a gate's rate is not built from the expression forms in
            :mod:`neuroclamp.rates`; the message names the channel and gate.
    """
    _check_voltage_protocol(voltage_protocol)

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
    result = simulate_voltage_clamp_rust(
        neuron, voltage_protocol, dict(initial_gating_state), initial_ca_i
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

    Returns:
        Structured array with the same fields as :func:`simulate_current_clamp`.

    Raises:
        ValueError: If ``current_external`` is empty or not finite,
            ``initial_gating_state`` does not have exactly the neuron's gate
            names, two channels share a gate name, or a channel parameter is
            not finite.
        TypeError: If a gate's rate is not built from the expression forms in
            :mod:`neuroclamp.rates`; the message names the channel and gate.
    """
    _check_current_external(current_external)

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
    result = simulate_current_clamp_rust(
        neuron,
        current_external,
        initial_V,
        dict(initial_gating_state),
        initial_ca_i,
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
        Exception: Whatever *simulate_fn* raises is re-raised while
            iterating, at that protocol's position; earlier results have
            already been yielded.
    """
    _check_max_workers(max_workers)
    return _simulate_batch_threads(neuron, list(protocols), simulate_fn, max_workers)


def simulate_current_clamp_batch(
    neuron: "Neuron",
    protocols: Iterable[np.ndarray],
    max_workers: int | None = None,
) -> Iterator[SimulationResult]:
    """Run a current-clamp protocol family, one sweep per protocol.

    Each sweep starts at rest, exactly as ``simulate_current_clamp(neuron,
    protocol)`` would, and the results are yielded in protocol order.

    The whole family runs in one call to the compiled core, its sweeps in
    parallel on a thread pool, and the results are yielded once all sweeps
    have finished.

    ``max_workers`` is checked when the function is called; the simulations
    start when the returned iterator is first advanced.  An empty *protocols*
    yields nothing.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Injected current per time step in µA/cm²: a sequence of
            1-D arrays, which may differ in length, or a 2-D array with one
            sweep per row.
        max_workers: Maximum number of threads.  ``None`` (default) uses one
            thread per CPU core.

    Returns:
        An iterator over structured arrays in the same order as *protocols*,
        one per sweep, each as :func:`simulate_current_clamp` returns.

    Raises:
        ValueError: At the call, if ``max_workers`` is less than 1.  While
            iterating, if a protocol is empty or not finite, if two channels
            share a gate name, or if a channel parameter is not finite.
        TypeError: While iterating, if a gate's rate is not built from the
            expression forms in :mod:`neuroclamp.rates`; the message names
            the channel and gate.
    """
    _check_max_workers(max_workers)
    return _current_clamp_batch(neuron, list(protocols), max_workers)


def simulate_voltage_clamp_batch(
    neuron: "Neuron",
    protocols: Iterable[np.ndarray],
    max_workers: int | None = None,
) -> Iterator[SimulationResult]:
    """Run a voltage-clamp protocol family, one sweep per protocol.

    Each sweep starts at steady state at its own first voltage, gates and
    intracellular Ca²⁺ alike, exactly as ``simulate_voltage_clamp(neuron,
    protocol)`` would, and the results are yielded in protocol order.

    The whole family runs in one call to the compiled core, its sweeps in
    parallel on a thread pool, and the results are yielded once all sweeps
    have finished.

    ``max_workers`` is checked when the function is called; the simulations
    start when the returned iterator is first advanced.  An empty *protocols*
    yields nothing.

    Args:
        neuron: The conductance-based neuron model to simulate.
        protocols: Command voltage per time step in mV: a sequence of 1-D
            arrays, which may differ in length, or a 2-D array with one sweep
            per row.
        max_workers: Maximum number of threads.  ``None`` (default) uses one
            thread per CPU core.

    Returns:
        An iterator over structured arrays in the same order as *protocols*,
        one per sweep, each as :func:`simulate_voltage_clamp` returns.

    Raises:
        ValueError: At the call, if ``max_workers`` is less than 1.  While
            iterating, if a protocol is empty or not finite, if two channels
            share a gate name, or if a channel parameter is not finite.
        TypeError: While iterating, if a gate's rate is not built from the
            expression forms in :mod:`neuroclamp.rates`; the message names
            the channel and gate.
    """
    _check_max_workers(max_workers)
    return _voltage_clamp_batch(neuron, list(protocols), max_workers)


def _check_max_workers(max_workers: int | None) -> None:
    """Reject a worker count below 1.

    Args:
        max_workers: Requested number of threads, or ``None`` for one per CPU
            core.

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
    executor = ThreadPoolExecutor(max_workers=max_workers or os.cpu_count())
    try:
        futures = [
            executor.submit(simulate_fn, neuron, protocol) for protocol in protocols
        ]
        for future in futures:
            yield future.result()
    finally:
        # Drop sweeps still queued when one raises or the caller stops
        # iterating; sweeps already running finish.
        executor.shutdown(wait=True, cancel_futures=True)


def _current_clamp_batch(
    neuron: "Neuron",
    protocols: Sequence[np.ndarray],
    max_workers: int | None,
) -> Iterator[SimulationResult]:
    """Run a current-clamp family on the compiled core, every sweep from rest.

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
    for protocol in protocols:
        _check_current_external(protocol)
    ca_i = _default_initial_ca_i(neuron, use_ca_init=True)
    gating_state = _initialize_gating_variables(neuron, neuron.v_rest, ca_i)
    yield from simulate_current_clamp_batch_rust(
        neuron, protocols, neuron.v_rest, gating_state, ca_i, max_workers
    )


def _voltage_clamp_batch(
    neuron: "Neuron",
    protocols: Sequence[np.ndarray],
    max_workers: int | None,
) -> Iterator[SimulationResult]:
    """Run a voltage-clamp family on the compiled core.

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
