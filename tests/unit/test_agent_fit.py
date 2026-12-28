"""Tests for the parameter search, on a made-up neuron (no simulation runs)."""

from collections.abc import Mapping

import pytest

from neuroclamp_agent._battery import BatteryResult, Measurement
from neuroclamp_agent._fit import fit, target_loss
from neuroclamp_agent._targets import Target

_REST = Target("resting_potential", -70.0, 1.0, 10)
_TAU = Target("time_constant", 10.0, 1.0, 10)


def _result(rest: float | None, tau: float | None) -> BatteryResult:
    """Build measurements of a made-up neuron.

    Args:
        rest: Resting potential.
        tau: Time constant.

    Returns:
        The measurements, made with three sweeps.
    """
    values = {"resting_potential": rest, "time_constant": tau}
    return BatteryResult({k: Measurement(k, v) for k, v in values.items()}, 3)


def _measure(parameters: Mapping[str, float]) -> BatteryResult:
    """Measure a made-up neuron whose metrics depend simply on two parameters.

    Args:
        parameters: Values of ``a`` and ``b``.

    Returns:
        The measurements, which are in range near ``a = 2`` and ``b = 5``.
    """
    return _result(-80.0 + 5.0 * parameters["a"], 50.0 / parameters["b"])


@pytest.mark.parametrize(
    ("rest", "tau", "loss"),
    [
        (-70.0, 10.0, 0.0),
        (-72.0, 12.0, 0.0),
        (-75.0, 10.0, 9.0 / 1.09),
        (-70.0, 14.0, 4.0 / 1.04),
        (None, 10.0, 100.0),
        (None, 14.0, 100.0 + 4.0 / 1.04),
    ],
)
def test_loss_is_the_squared_distance_from_the_range(
    rest: float | None, tau: float | None, loss: float
) -> None:
    """Distances count from 2 SD, in SD, and a missing value has a fixed loss.

    Args:
        rest: Resting potential.
        tau: Time constant.
        loss: The expected loss.
    """
    assert target_loss((_REST, _TAU), _result(rest, tau)) == pytest.approx(loss)


def test_loss_falls_toward_the_range_however_far_the_value_is() -> None:
    """A far-off value is worse than a closer one and better than a missing one."""
    losses = [
        target_loss((_REST,), _result(rest, None)) for rest in (-40.0, 0.0, 90.0, None)
    ]

    assert losses == sorted(set(losses))


def test_fit_reaches_the_targets_and_stops() -> None:
    """The search ends at the first parameters in range and counts what it used."""
    bounds = {"a": (0.1, 10.0), "b": (0.5, 50.0)}
    found = fit(_measure, (_REST, _TAU), {"a": 8.0, "b": 30.0}, bounds, 200)

    assert found.stop_reason == "targets_reached"
    assert target_loss((_REST, _TAU), found.best) == 0.0
    assert found.best == _measure(found.parameters)
    start = found.start.measurements
    assert start["resting_potential"].value == pytest.approx(-40.0)
    assert start["time_constant"].value == pytest.approx(5.0 / 3.0)
    assert 1 < found.evaluations < 200
    assert found.sweep_count == 3 * found.evaluations


def test_fit_that_cannot_reach_a_target_returns_the_best_at_the_bound() -> None:
    """With bounds that exclude the target, the nearest bound is proposed."""
    bounds = {"a": (4.0, 10.0)}
    measured: list[float] = []

    def measure(parameters: Mapping[str, float]) -> BatteryResult:
        """Measure with ``b`` fixed, and note the value of ``a``.

        Args:
            parameters: The value of ``a``.

        Returns:
            The measurements.
        """
        measured.append(parameters["a"])
        return _measure({**parameters, "b": 5.0})

    found = fit(measure, (_REST, _TAU), {"a": 8.0}, bounds, 200)

    assert found.stop_reason == "converged"
    assert found.parameters["a"] == pytest.approx(4.0, rel=0.01)
    assert found.parameters["a"] >= 4.0
    assert found.evaluations == len(measured) == len(set(measured))


def test_fit_keeps_to_the_evaluation_limit() -> None:
    """The best of the allowed evaluations is returned."""
    bounds = {"a": (0.1, 10.0), "b": (0.5, 50.0)}
    found = fit(_measure, (_REST, _TAU), {"a": 8.0, "b": 30.0}, bounds, 2)

    assert found.evaluations == 2
    assert found.stop_reason == "evaluation_limit"
