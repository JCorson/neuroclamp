"""Tests for the agent's run limits (no simulation runs)."""

from neuroclamp import _spec
from neuroclamp_agent._limits import VOLTAGE_BOUND_MV


def test_voltage_bound_matches_the_integrator() -> None:
    """The bound that marks a cut-off trace is the one the integrator applies."""
    assert (-VOLTAGE_BOUND_MV, VOLTAGE_BOUND_MV) == (
        _spec._V_CLAMP_MIN,
        _spec._V_CLAMP_MAX,
    )
