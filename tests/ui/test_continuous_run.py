"""Tests for the simulation each continuous-mode iteration runs."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("reflex")

import neuroclamp  # noqa: E402
from neuroclamp.constants import CURRENT_CLAMP, VOLTAGE_CLAMP  # noqa: E402
from neuroclamp_ui.state.simulation import _continuous_run  # noqa: E402

_HH = "Squid Giant Axon (Classic HH)"


def _end_state(
    neuron: neuroclamp.Neuron, result: np.ndarray
) -> tuple[float, dict[str, float], float]:
    """Return the final ``(V, gating_state, ca_i)`` of a run.

    Args:
        neuron: The simulated neuron.
        result: Its simulation result.

    Returns:
        The state continuous mode carries into the next iteration.
    """
    gates = {gv.name: float(result[gv.name][-1]) for gv in neuron.all_gating_variables}
    return float(result["voltage"][-1]), gates, neuron.Ca_in


@pytest.mark.parametrize(
    ("mode", "stimulus", "fresh"),
    [
        (CURRENT_CLAMP, np.full(400, 5.0), neuroclamp.simulate_current_clamp),
        (VOLTAGE_CLAMP, np.full(400, -20.0), neuroclamp.simulate_voltage_clamp),
    ],
)
def test_first_iteration_runs_the_usual_simulation(mode, stimulus, fresh) -> None:
    """Without a prior state, an iteration is an ordinary run of its clamp mode.

    Args:
        mode: Clamp mode.
        stimulus: Injected current or command voltage.
        fresh: The library runner for that mode.
    """
    neuron = neuroclamp.NEURON_PRESETS[_HH]()
    result = _continuous_run(mode, neuron, stimulus, None)()
    np.testing.assert_array_equal(result, fresh(neuron, stimulus))


@pytest.mark.parametrize(
    ("mode", "stimulus"),
    [(CURRENT_CLAMP, np.full(400, 5.0)), (VOLTAGE_CLAMP, np.full(400, -20.0))],
)
def test_later_iterations_resume_where_the_previous_one_ended(mode, stimulus) -> None:
    """An iteration with a prior state starts from exactly that state.

    Args:
        mode: Clamp mode.
        stimulus: Injected current or command voltage.
    """
    neuron = neuroclamp.NEURON_PRESETS[_HH]()
    first = _continuous_run(mode, neuron, stimulus, None)()
    v_end, gates_end, ca_end = _end_state(neuron, first)

    second = _continuous_run(mode, neuron, stimulus, (v_end, gates_end, ca_end))()

    for name, value in gates_end.items():
        assert second[name][0] == pytest.approx(value)
    if mode == CURRENT_CLAMP:
        assert second["voltage"][0] == pytest.approx(v_end)
