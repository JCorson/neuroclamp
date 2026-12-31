"""Tests for the simulation each continuous-mode iteration runs."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("reflex")

import neuroclamp  # noqa: E402
from neuroclamp.constants import (  # noqa: E402
    CURRENT_CLAMP,
    SQUID_GIANT_AXON,
    STEP_PROTOCOL,
    STN,
    VOLTAGE_CLAMP,
)
from neuroclamp_ui.state.simulation import _continuous_run  # noqa: E402


def _step(clamp_mode: str) -> neuroclamp.ClampProtocol:
    """Return a one-sweep Step protocol.

    Args:
        clamp_mode: Clamp mode of the protocol.

    Returns:
        A 5 µA/cm² current step or a step to -20 mV.
    """
    if clamp_mode == CURRENT_CLAMP:
        return neuroclamp.build_current_protocol(
            STEP_PROTOCOL, min_stimulus=5.0, max_stimulus=5.0
        )
    return neuroclamp.build_voltage_protocol(
        STEP_PROTOCOL, min_stimulus=-20.0, max_stimulus=-20.0
    )


def test_first_current_clamp_iteration_starts_at_rest_under_the_hold() -> None:
    """Without a prior state, a held neuron starts settled at its held rest."""
    neuron = neuroclamp.NEURON_PRESETS[STN]()
    protocol = neuroclamp.build_current_protocol(
        STEP_PROTOCOL, min_stimulus=0.0, max_stimulus=0.0, holding_current=-2.0
    )
    voltage = _continuous_run(neuron, protocol, protocol.stimulus[0], None)()["voltage"]
    assert voltage[0] == neuroclamp.starting_state(neuron, -2.0).V
    assert np.ptp(voltage) < 1e-3


def test_first_voltage_clamp_iteration_is_an_ordinary_run() -> None:
    """Without a prior state, voltage clamp starts at its first command voltage."""
    neuron = neuroclamp.NEURON_PRESETS[SQUID_GIANT_AXON]()
    protocol = _step(VOLTAGE_CLAMP)
    stimulus = protocol.stimulus[0]
    np.testing.assert_array_equal(
        _continuous_run(neuron, protocol, stimulus, None)(),
        neuroclamp.simulate_voltage_clamp(neuron, stimulus),
    )


@pytest.mark.parametrize("mode", [CURRENT_CLAMP, VOLTAGE_CLAMP])
def test_later_iterations_resume_where_the_previous_one_ended(mode: str) -> None:
    """An iteration with a prior state starts from exactly that state.

    Args:
        mode: Clamp mode.
    """
    neuron = neuroclamp.NEURON_PRESETS[SQUID_GIANT_AXON]()
    protocol = _step(mode)
    stimulus = protocol.stimulus[0]
    first = _continuous_run(neuron, protocol, stimulus, None)()
    end = neuroclamp.final_state(first, neuron)

    second = _continuous_run(neuron, protocol, stimulus, end)()

    for name, value in end.gating.items():
        assert second[name][0] == pytest.approx(value)
    if mode == CURRENT_CLAMP:
        assert second["voltage"][0] == pytest.approx(end.V)
