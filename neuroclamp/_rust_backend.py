"""Current- and voltage-clamp simulation on the compiled Rust core.

:func:`simulate_current_clamp_rust` and :func:`simulate_voltage_clamp_rust`
are what :func:`~neuroclamp.simulate_current_clamp` and
:func:`~neuroclamp.simulate_voltage_clamp` run, with the sweeps in parallel on
the core's thread pool.  Each lowers the neuron to a model spec
(:func:`neuroclamp._spec.lower`), integrates it in ``neuroclamp._core``, and
returns a structured array whose fields are ``time``, ``voltage``, one
current per channel, ``Itotal``, one field per gate, and ``ca_i`` when the
neuron has Ca²⁺ dynamics.

The integrators perform the floating-point operations in the order the spec
documents.  Integer powers above 2 (gate powers and Hill coefficients) are
computed by repeated multiplication instead of C ``pow``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

from . import _core
from ._spec import lower
from .constants import SIM_SAMPLING_FREQ
from .protocols.common import _sample_times

if TYPE_CHECKING:
    from .clamp_simulations import SimulationResult
    from .neuron import Neuron

# The integration time step in ms, one sampling interval at SIM_SAMPLING_FREQ.
_DT_MS = 1.0 / SIM_SAMPLING_FREQ * 1000.0


def simulate_current_clamp_rust(
    neuron: Neuron,
    sweeps: np.ndarray,
    initial_V: float,
    initial_gating_state: Mapping[str, float],
    initial_ca_i: float,
    num_threads: int | None = None,
) -> SimulationResult:
    """Run current-clamp sweeps in parallel on the Rust core.

    Every sweep starts from the same state.  The sweeps run on a thread pool
    inside one call, so the neuron is lowered and compiled once.

    Args:
        neuron: The neuron to simulate.  Every gate must be built from the
            rate expressions in :mod:`neuroclamp.rates`.
        sweeps: Injected current in µA/cm², of shape ``(n_sweeps, n_steps)``;
            already checked to be non-empty and finite.
        initial_V: Initial membrane voltage in mV.
        initial_gating_state: Initial gate values keyed by gate name.
        initial_ca_i: Initial intracellular Ca²⁺ in mM; held constant when
            the neuron has no Ca²⁺ dynamics.
        num_threads: Number of threads to run the sweeps on.  ``None``
            (default) uses one per CPU core.

    Returns:
        Structured array of shape ``(n_sweeps, n_steps)``.

    Raises:
        neuroclamp._spec.UnloweredRateError: If a gate's rate is not built
            from the standard expression forms.
        ValueError: If gate names repeat across channels, or if
            ``initial_gating_state`` does not have exactly the neuron's gate
            names.
    """
    model, (gates0,) = _prepare(neuron, [initial_gating_state])
    blocks = model.simulate_current_clamp_batch(
        [np.ascontiguousarray(sweep, dtype=np.float64) for sweep in sweeps],
        float(initial_V),
        gates0,
        float(initial_ca_i),
        _DT_MS,
        num_threads,
    )
    return _to_structured(neuron, blocks)


def simulate_voltage_clamp_rust(
    neuron: Neuron,
    sweeps: np.ndarray,
    initial_gating_states: Sequence[Mapping[str, float]],
    initial_ca_is: Sequence[float],
    num_threads: int | None = None,
) -> SimulationResult:
    """Run voltage-clamp sweeps in parallel on the Rust core.

    Each sweep has its own initial gate values and Ca²⁺, because a fresh
    voltage-clamp run starts at steady state at its protocol's first
    voltage.  The sweeps run on a thread pool inside one call, so the neuron
    is lowered and compiled once.

    Args:
        neuron: The neuron to simulate.  Every gate must be built from the
            rate expressions in :mod:`neuroclamp.rates`.
        sweeps: Prescribed voltage in mV, of shape ``(n_sweeps, n_steps)``;
            already checked to be non-empty and finite.
        initial_gating_states: Initial gate values keyed by gate name, one
            mapping per sweep.
        initial_ca_is: Initial intracellular Ca²⁺ in mM, one per sweep; held
            constant when the neuron has no Ca²⁺ dynamics.
        num_threads: Number of threads to run the sweeps on.  ``None``
            (default) uses one per CPU core.

    Returns:
        Structured array of shape ``(n_sweeps, n_steps)``.

    Raises:
        neuroclamp._spec.UnloweredRateError: If a gate's rate is not built
            from the standard expression forms.
        ValueError: If gate names repeat across channels, or if a gating
            state does not have exactly the neuron's gate names.
    """
    model, gates0 = _prepare(neuron, initial_gating_states)
    blocks = model.simulate_voltage_clamp_batch(
        [np.ascontiguousarray(sweep, dtype=np.float64) for sweep in sweeps],
        gates0,
        [float(ca_i) for ca_i in initial_ca_is],
        _DT_MS,
        num_threads,
    )
    return _to_structured(neuron, blocks)


def _prepare(
    neuron: Neuron, gating_states: Sequence[Mapping[str, float]]
) -> tuple[_core.Model, list[list[float]]]:
    """Compile a neuron and order initial gate values for the Rust core.

    The neuron is lowered first: lowering rejects duplicate gate names, which
    would otherwise surface as a confusing gating-state key mismatch.

    Args:
        neuron: The neuron to compile.
        gating_states: Initial gate values keyed by gate name, one dict per
            simulation.

    Returns:
        The compiled model and, for each dict, its gate values in
        ``neuron.all_gating_variables`` order.

    Raises:
        ValueError: If gate names repeat across channels, or the keys of a
            gating state are not exactly the neuron's gate names.
    """
    spec = lower(neuron)
    gates = neuron.all_gating_variables
    expected = sorted(g.name for g in gates)
    ordered: list[list[float]] = []
    for gating_state in gating_states:
        if sorted(gating_state) != expected:
            raise ValueError(
                "initial_state.gating keys do not match the neuron's gating variables: "
                f"got {sorted(gating_state)}, expected {expected}"
            )
        ordered.append([float(gating_state[g.name]) for g in gates])
    return _core.Model(json.dumps(spec)), ordered


def _to_structured(neuron: Neuron, blocks: Sequence[np.ndarray]) -> SimulationResult:
    """Wrap the Rust core's column blocks in the library's structured array.

    The Rust core returns, per sweep, the columns ``voltage``, one current per
    channel, ``Itotal``, one value per gate, and ``ca_i`` with Ca²⁺ dynamics, in
    both clamp modes.  The result has the same fields in the same order, after a
    ``time`` field.

    Every field is a float64, so the structured array is a view of a plain 3-D
    table that has one column per field.  Each block is copied into that table in
    a single pass over memory; assigning field by field would traverse the whole
    array once per field, which is slow for long traces.

    Args:
        neuron: The simulated neuron, which fixes the column names.
        blocks: ``(n_steps, n_columns)`` output of the Rust core, one per sweep,
            all of the same length.

    Returns:
        The structured result, of shape ``(n_sweeps, n_steps)``.

    Raises:
        RuntimeError: If the Rust core returned an unexpected number of columns.
    """
    names = ["voltage", *(ch.current_name for ch in neuron.channels), "Itotal"]
    names += [g.name for g in neuron.all_gating_variables]
    if neuron.calcium_dynamics is not None:
        names.append("ca_i")
    n_steps, n_columns = blocks[0].shape
    if n_columns != len(names):
        raise RuntimeError(
            f"Rust core returned {n_columns} columns, expected {len(names)}"
        )
    dtype = np.dtype([("time", np.float64)] + [(name, np.float64) for name in names])
    table = np.empty((len(blocks), n_steps, len(names) + 1), dtype=np.float64)
    table[:, :, 0] = _sample_times(n_steps, SIM_SAMPLING_FREQ)
    for row, columns in zip(table, blocks, strict=True):
        row[:, 1:] = columns
    return cast("SimulationResult", table.view(dtype).reshape(len(blocks), n_steps))
