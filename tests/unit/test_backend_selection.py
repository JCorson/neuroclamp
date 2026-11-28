"""Tests for choosing a simulation backend, including ``backend="auto"``.

These resolve the backend for a neuron without running a simulation.
"""

from __future__ import annotations

import sys

import pytest

import neuroclamp as nc
from neuroclamp import Neuron
from neuroclamp.channels import GatingVariable, IonChannel, IonSpecies, NernstSpec
from neuroclamp.clamp_simulations import _resolve_backend
from neuroclamp.rates import Const, ExpLinear, VoltageOnlyFn


def _neuron_with_gates(*gates: GatingVariable) -> Neuron:
    """Build a neuron with one K⁺ channel per gate.

    Args:
        *gates: One gate for each channel.

    Returns:
        The neuron.
    """
    return Neuron(
        channels=tuple(
            IonChannel(
                name=f"K{i}",
                g_max=1.0,
                gating_variables=(gate,),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            )
            for i, gate in enumerate(gates)
        )
    )


@pytest.mark.parametrize("key", list(nc.NEURON_PRESETS))
def test_auto_picks_rust_for_every_preset(key) -> None:
    """Every built-in preset compiles, so ``"auto"`` runs it on Rust.

    Args:
        key: Neuron preset name.
    """
    assert _resolve_backend(nc.NEURON_PRESETS[key](), "auto") == "rust"


def test_auto_falls_back_to_python_for_a_plain_function_rate() -> None:
    """A gate wrapping a Python function cannot compile, so ``"auto"`` uses Python."""
    gate = GatingVariable(
        name="w",
        power=1,
        alpha=VoltageOnlyFn(lambda v, ca: 0.1),
        beta=ExpLinear(0.01, -55.0, 10.0),
    )
    assert _resolve_backend(_neuron_with_gates(gate), "auto") == "python"


def test_auto_falls_back_to_python_for_repeated_gate_names() -> None:
    """Repeated gate names cannot be lowered, so ``"auto"`` uses Python."""
    gate = GatingVariable(name="n", power=1, alpha=Const(0.1), beta=Const(0.2))
    assert _resolve_backend(_neuron_with_gates(gate, gate), "auto") == "python"


def test_auto_falls_back_to_python_without_the_compiled_core(monkeypatch) -> None:
    """Without the compiled extension (a source checkout), ``"auto"`` uses Python.

    Args:
        monkeypatch: Pytest fixture used to hide ``neuroclamp._core``.
    """
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "neuroclamp._core", None)
    monkeypatch.delattr(nc, "_core", raising=False)
    neuron = nc.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    assert _resolve_backend(neuron, "auto") == "python"


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_explicit_backends_are_kept(backend) -> None:
    """An explicit backend is used as given, even for a neuron Rust cannot run.

    Args:
        backend: The requested backend.
    """
    gate = GatingVariable(
        name="w", power=1, alpha=VoltageOnlyFn(lambda v, ca: 0.1), beta=Const(0.2)
    )
    assert _resolve_backend(_neuron_with_gates(gate), backend) == backend


@pytest.mark.parametrize("backend", ["numba", "Auto", ""])
def test_unknown_backend_names_are_rejected(backend) -> None:
    """Only ``"python"``, ``"rust"`` and ``"auto"`` are accepted.

    Args:
        backend: An invalid backend name.
    """
    neuron = nc.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    with pytest.raises(ValueError, match="'python', 'rust' or 'auto'"):
        _resolve_backend(neuron, backend)
