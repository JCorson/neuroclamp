"""A 2-D stimulus runs one sweep per row on the compiled core.

The sweeps run in one call to the compiled core, on its thread pool.  Each row
of the result must equal a 1-D run of that row exactly: a family only
parallelizes.
"""

from __future__ import annotations

import numpy as np
import pytest

import neuroclamp as nc
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CURRENT_CLAMP,
    PURKINJE,
    SQUID_GIANT_AXON,
)

# Every multi-sweep protocol preset, in both clamp modes.
FAMILIES = [
    key
    for key in nc.PROTOCOL_PRESETS
    if nc.build_protocol_from_preset(key, PURKINJE).stimulus.shape[0] > 1
]
NEURONS = [PURKINJE, CA1_PYRAMIDAL]
SIMULATE_FNS = [nc.simulate_current_clamp, nc.simulate_voltage_clamp]


def _simulate_fn(protocol: str):
    """Return the simulation function for a protocol preset's clamp mode.

    Args:
        protocol: Key in :data:`neuroclamp.PROTOCOL_PRESETS`.

    Returns:
        :func:`neuroclamp.simulate_current_clamp` or
        :func:`neuroclamp.simulate_voltage_clamp`.
    """
    if nc.PROTOCOL_PRESETS[protocol]["clamp_mode"] == CURRENT_CLAMP:
        return nc.simulate_current_clamp
    return nc.simulate_voltage_clamp


@pytest.mark.parametrize("neuron_key", NEURONS)
@pytest.mark.parametrize("protocol", FAMILIES)
def test_each_row_equals_its_1d_run(neuron_key, protocol) -> None:
    """Each row of a family's result equals a 1-D run of that row.

    Args:
        neuron_key: Neuron preset name.
        protocol: Multi-sweep protocol preset name.
    """
    neuron = nc.NEURON_PRESETS[neuron_key]()
    sweeps = nc.build_protocol_from_preset(protocol, neuron_key).stimulus
    simulate_fn = _simulate_fn(protocol)
    family = simulate_fn(neuron, sweeps)
    assert family.shape == sweeps.shape
    for result, sweep in zip(family, sweeps, strict=True):
        single = simulate_fn(neuron, sweep)
        assert result.dtype == single.dtype
        np.testing.assert_array_equal(result, single)


@pytest.mark.parametrize("simulate_fn", SIMULATE_FNS)
@pytest.mark.parametrize("shape", [(40,), (1, 40), (3, 40)])
def test_result_has_the_shape_of_the_stimulus(simulate_fn, shape) -> None:
    """The result's shape follows the stimulus, even for a one-row family.

    Args:
        simulate_fn: Simulation function for the clamp mode under test.
        shape: Stimulus shape.
    """
    neuron = nc.NEURON_PRESETS[SQUID_GIANT_AXON]()
    result = simulate_fn(neuron, np.zeros(shape))
    assert result.shape == shape
    assert result["voltage"].shape == shape


def test_voltage_clamp_starts_each_sweep_at_its_own_holding() -> None:
    """Voltage-clamp sweeps start at steady state at their own first voltage."""
    neuron = nc.NEURON_PRESETS[SQUID_GIANT_AXON]()
    sweeps = np.stack([np.full(200, holding) for holding in (-100.0, -65.0, -30.0)])
    starts = nc.simulate_voltage_clamp(neuron, sweeps)["h"][:, 0]
    # h inactivates with depolarization, so its steady state falls.
    assert starts[0] > starts[1] > starts[2]


@pytest.mark.parametrize("simulate_fn", SIMULATE_FNS)
def test_thread_count_does_not_change_results(simulate_fn) -> None:
    """``max_threads`` caps the threads without changing any sweep.

    Args:
        simulate_fn: Simulation function for the clamp mode under test.
    """
    neuron = nc.NEURON_PRESETS[SQUID_GIANT_AXON]()
    sweeps = np.stack([np.full(300, -65.0 + 5.0 * k) for k in range(5)])
    np.testing.assert_array_equal(
        simulate_fn(neuron, sweeps, max_threads=1), simulate_fn(neuron, sweeps)
    )


@pytest.mark.parametrize("simulate_fn", SIMULATE_FNS)
def test_nonpositive_max_threads_is_rejected(simulate_fn) -> None:
    """``max_threads`` below 1 raises.

    Args:
        simulate_fn: Simulation function for the clamp mode under test.
    """
    neuron = nc.NEURON_PRESETS[SQUID_GIANT_AXON]()
    with pytest.raises(ValueError, match="max_threads must be at least 1"):
        simulate_fn(neuron, np.zeros(10), max_threads=0)


@pytest.mark.parametrize("simulate_fn", SIMULATE_FNS)
@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.array([]), "must not be empty"),
        (np.zeros((0, 10)), "must not be empty"),
        (np.zeros((2, 0)), "must not be empty"),
        (np.array([0.0, np.nan]), "must not contain"),
        (np.array([[0.0, 0.0], [0.0, np.inf]]), "must not contain"),
        (np.float64(0.0), "must be 1-D or 2-D"),
        (np.zeros((2, 2, 2)), "must be 1-D or 2-D"),
    ],
    ids=["empty", "no-sweeps", "no-steps", "nan", "inf-in-row", "0d", "3d"],
)
def test_invalid_stimulus_is_rejected(simulate_fn, bad, message) -> None:
    """An empty, non-finite, or wrongly shaped stimulus is rejected.

    Args:
        simulate_fn: Simulation function for the clamp mode under test.
        bad: The invalid stimulus.
        message: Part of the expected error message.
    """
    neuron = nc.NEURON_PRESETS[SQUID_GIANT_AXON]()
    with pytest.raises(ValueError, match=message):
        simulate_fn(neuron, bad)


@pytest.mark.parametrize("simulate_fn", SIMULATE_FNS)
def test_final_state_resumes_every_sweep(simulate_fn) -> None:
    """A state read from one sweep is where every later sweep starts.

    Args:
        simulate_fn: Simulation function for the clamp mode under test.
    """
    neuron = nc.NEURON_PRESETS[PURKINJE]()
    first = simulate_fn(neuron, np.full(400, -20.0))
    state = nc.final_state(first, neuron)
    assert state.V == first["voltage"][-1]
    assert state.ca_i == first["ca_i"][-1]
    second = simulate_fn(neuron, np.zeros((2, 10)), initial_state=state)
    for name, value in state.gating.items():
        np.testing.assert_array_equal(second[name][:, 0], [value, value])


def test_final_state_of_a_family_is_rejected() -> None:
    """``final_state`` reads one sweep, not a family."""
    neuron = nc.NEURON_PRESETS[SQUID_GIANT_AXON]()
    family = nc.simulate_current_clamp(neuron, np.zeros((2, 10)))
    with pytest.raises(ValueError, match="one sweep"):
        nc.final_state(family, neuron)
