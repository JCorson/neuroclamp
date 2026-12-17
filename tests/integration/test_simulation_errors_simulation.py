"""The simulation functions reject neurons and states they cannot run.

Each case raises before or at the start of the simulation, with a message that
names what to fix.
"""

from __future__ import annotations

import numpy as np
import pytest

import neuroclamp as nc
from neuroclamp import CalciumDynamics, Neuron
from neuroclamp.channels import GatingVariable, IonChannel, IonSpecies, NernstSpec
from neuroclamp.rates import ExpLinear, Rate, Sigmoid

# 40 ms at 40 kHz.
_STEPS = 1600
_STIMULUS = np.zeros(_STEPS)
_STIMULUS[200:1200] = 10.0
_COMMAND = np.full(_STEPS, -80.0)
_COMMAND[200:1000] = 0.0

_KD_MM = 5e-4


class _OpaqueRate(Rate):
    """A custom rate that no expression form describes."""

    def __call__(self, V: float, ca_i: float) -> float:
        """Return a constant rate.

        Args:
            V: Membrane voltage in mV (ignored).
            ca_i: Intracellular Ca²⁺ concentration in mM (ignored).

        Returns:
            0.1 per ms.
        """
        return 0.1


class _UndeclaredHillAlpha(Rate):
    """A Ca²⁺-dependent custom rate that does not declare its dependence."""

    def __call__(self, V: float, ca_i: float) -> float:
        """Return the forward rate of a gate relaxing to a Hill fraction.

        Args:
            V: Membrane voltage in mV (ignored).
            ca_i: Intracellular Ca²⁺ concentration in mM.

        Returns:
            The rate in 1/ms.
        """
        return ca_i / (ca_i + _KD_MM)


def _single_gate_neuron(gate: GatingVariable) -> Neuron:
    """Build a neuron with one K⁺ channel carrying one gate.

    Args:
        gate: The channel's only gate.

    Returns:
        The neuron.
    """
    return Neuron(
        channels=(
            IonChannel(
                name="Kx",
                g_max=1.0,
                gating_variables=(gate,),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            ),
        )
    )


def _custom_rate_neuron() -> Neuron:
    """Build a neuron whose gate ``w`` has a custom forward rate.

    Returns:
        The neuron.
    """
    return _single_gate_neuron(
        GatingVariable("w", 1, _OpaqueRate(), ExpLinear(0.01, -55.0, 10.0))
    )


def _calcium_channel_neuron(*, dynamics: bool) -> Neuron:
    """Build a small neuron with a Ca²⁺ channel, with or without Ca²⁺ dynamics.

    Args:
        dynamics: Whether to attach :class:`CalciumDynamics`.

    Returns:
        The neuron.
    """
    gate = GatingVariable(
        name="d",
        power=2,
        alpha=Sigmoid(1.0, -20.0, 5.0),
        beta=Sigmoid(1.0, -20.0, -5.0),
    )
    return Neuron(
        channels=(
            IonChannel(
                name="CaL",
                g_max=0.5,
                gating_variables=(gate,),
                reversal_spec=NernstSpec(IonSpecies.CALCIUM),
                carries_calcium=True,
            ),
            IonChannel(
                name="L",
                g_max=0.1,
                gating_variables=(),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            ),
        ),
        calcium_dynamics=CalciumDynamics() if dynamics else None,
    )


@pytest.mark.parametrize(
    "run",
    [
        lambda n: nc.simulate_current_clamp(n, _STIMULUS),
        lambda n: nc.simulate_voltage_clamp(n, _COMMAND),
        lambda n: nc.simulate_current_clamp(n, np.stack([_STIMULUS])),
        lambda n: nc.simulate_voltage_clamp(n, np.stack([_COMMAND])),
    ],
    ids=["current", "voltage", "current-family", "voltage-family"],
)
def test_custom_rate_raises_a_type_error_naming_the_gate(run) -> None:
    """A rate not built from the expression forms cannot be simulated.

    Args:
        run: Runs a simulation function on the neuron.
    """
    with pytest.raises(TypeError, match="channel 'Kx', gate 'w'"):
        run(_custom_rate_neuron())


def test_undeclared_calcium_dependent_rate_is_rejected() -> None:
    """A custom Ca²⁺-dependent rate is rejected even though it declares nothing."""
    gate = GatingVariable("q", 1, _UndeclaredHillAlpha(), _OpaqueRate())
    with pytest.raises(TypeError, match="channel 'Kx', gate 'q'"):
        nc.simulate_voltage_clamp(_single_gate_neuron(gate), _COMMAND)


def test_mismatched_gating_state_is_rejected() -> None:
    """A run from an explicit state with the wrong gate names raises ``ValueError``."""
    neuron = nc.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    with pytest.raises(ValueError, match="initial_state.gating keys"):
        nc.simulate_current_clamp(
            neuron, _STIMULUS, initial_state=nc.ClampState(V=-65.0, gating={"m": 0.05})
        )
    with pytest.raises(ValueError, match="initial_state.gating keys"):
        nc.simulate_voltage_clamp(
            neuron,
            _COMMAND,
            initial_state=nc.ClampState(V=float(_COMMAND[0]), gating={"m": 0.05}),
        )


def test_sweeps_of_different_lengths_are_rejected() -> None:
    """A list of sweeps of different lengths names the one-call-each rule."""
    neuron = nc.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    commands = np.array([_COMMAND[:400], _COMMAND], dtype=object)
    stimuli = np.array([_STIMULUS[:400], _STIMULUS], dtype=object)
    with pytest.raises(ValueError, match="voltage_protocol .* one call each"):
        nc.simulate_voltage_clamp(neuron, commands)
    with pytest.raises(ValueError, match="current_external .* one call each"):
        nc.simulate_current_clamp(neuron, stimuli)


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("V", {"V": float("nan")}),
        ("ca_i", {"ca_i": float("inf")}),
        ("gating", {"gating_m": float("nan")}),
    ],
)
def test_non_finite_initial_state_is_rejected(field, change) -> None:
    """A starting state holding NaN or Inf raises instead of returning NaN traces.

    Args:
        field: The ``ClampState`` field the error names.
        change: The non-finite value to put in the state.
    """
    neuron = nc.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    state = nc.final_state(nc.simulate_current_clamp(neuron, _STIMULUS), neuron)
    gating = dict(state.gating)
    if "gating_m" in change:
        gating["m"] = change["gating_m"]
    bad = nc.ClampState(
        V=change.get("V", state.V), gating=gating, ca_i=change.get("ca_i", state.ca_i)
    )
    with pytest.raises(ValueError, match=f"initial_state.{field}"):
        nc.simulate_current_clamp(neuron, _STIMULUS, initial_state=bad)
    if field != "V":
        with pytest.raises(ValueError, match=f"initial_state.{field}"):
            nc.simulate_voltage_clamp(neuron, _COMMAND, initial_state=bad)


def test_voltage_clamp_ignores_a_non_finite_initial_voltage() -> None:
    """Voltage clamp does not use ``V``, so a NaN there still runs."""
    neuron = nc.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    state = nc.final_state(nc.simulate_voltage_clamp(neuron, _COMMAND), neuron)
    result = nc.simulate_voltage_clamp(
        neuron,
        _COMMAND,
        initial_state=nc.ClampState(
            V=float("nan"), gating=state.gating, ca_i=state.ca_i
        ),
    )
    assert np.all(np.isfinite(result["Itotal"]))


def test_duplicate_gate_names_are_reported() -> None:
    """Gate names repeated across channels are named as the problem."""
    gate = GatingVariable(
        name="n",
        power=1,
        alpha=ExpLinear(0.01, -55.0, 10.0),
        beta=Sigmoid(0.125, -65.0, -80.0),
    )
    neuron = Neuron(
        channels=tuple(
            IonChannel(
                name=name,
                g_max=1.0,
                gating_variables=(gate,),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            )
            for name in ("K1", "K2")
        )
    )
    with pytest.raises(ValueError, match="unique across channels"):
        nc.simulate_current_clamp(
            neuron, _STIMULUS, initial_state=nc.ClampState(V=-65.0, gating={"n": 0.3})
        )


@pytest.mark.parametrize("dynamics", [True, False], ids=["dynamics", "constant"])
def test_calcium_channel_runs_with_and_without_dynamics(dynamics) -> None:
    """A Ca²⁺ channel simulates in both clamp modes, with ``ca_i`` only if dynamic.

    Args:
        dynamics: Whether the neuron has Ca²⁺ dynamics.
    """
    neuron = _calcium_channel_neuron(dynamics=dynamics)
    for result in (
        nc.simulate_current_clamp(neuron, _STIMULUS),
        nc.simulate_voltage_clamp(neuron, _COMMAND),
    ):
        assert len(result) == _STEPS
        assert ("ca_i" in (result.dtype.names or ())) == dynamics
        assert np.all(np.isfinite(result["voltage"]))
        assert np.all(np.isfinite(result["ICaL"]))
