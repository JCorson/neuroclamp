"""Numerical search for parameters that bring a neuron into its target ranges.

The caller chooses which parameters may change and how far. That choice needs
knowledge of the cell; the search does not, and it cannot tell a target that no
parameters reach from one that these parameters do not reach.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ._battery import BatteryResult
from ._targets import Target
from .results import FitStopReason

#: Contribution to the loss of a value the neuron does not have, which that of a
#: far-off value approaches. Having a value is then always better than not having
#: it, one far-off value does not hide the others, and getting closer always
#: lowers the loss, so the search has a direction to follow from any start.
_MAX_TARGET_LOSS = 100.0

#: Size of the first steps, as a fraction of each parameter's range on a log scale.
#: Smaller first steps can leave the search in a local minimum near its start.
_FIRST_STEP = 0.25

#: Convergence: spread of the parameters, on a natural-log scale, and of the loss.
_PARAMETER_TOLERANCE = 1e-3
_LOSS_TOLERANCE = 1e-6


class _Stop(Exception):
    """Ends the optimizer from inside the function it minimizes."""


@dataclass(frozen=True)
class FitResult:
    """The best parameters a search found.

    Attributes:
        parameters: Their values, keyed by name.
        start: The measurements at the start of the search.
        best: The measurements with those parameters.
        evaluations: Different parameter sets measured, including the start.
        sweep_count: Sweeps simulated to measure them.
        stop_reason: Why the search ended.
    """

    parameters: dict[str, float]
    start: BatteryResult
    best: BatteryResult
    evaluations: int
    sweep_count: int
    stop_reason: FitStopReason


def target_loss(targets: Sequence[Target], result: BatteryResult) -> float:
    """Return how far measurements lie outside their target ranges.

    Args:
        targets: The published measurements to reach.
        result: The neuron's measurements.

    Returns:
        The sum over the targets of the squared distance from the range, in
        standard deviations, leveling off below the loss of a missing value; 0 when
        every value is within its range.
    """
    total = 0.0
    for target in targets:
        value = result.measurements[target.metric].value
        if value is None:
            total += _MAX_TARGET_LOSS
            continue
        outside = max(target.low - value, value - target.high, 0.0) / target.sd
        total += outside**2 / (1.0 + outside**2 / _MAX_TARGET_LOSS)
    return total


def fit(
    measure: Callable[[Mapping[str, float]], BatteryResult],
    targets: Sequence[Target],
    start: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    max_evaluations: int,
) -> FitResult:
    """Search for parameters that bring every target into its range.

    A Nelder-Mead simplex search on the logarithms of the parameters, since a
    conductance matters by its ratio. It uses no random numbers, so it repeats
    exactly. It ends as soon as every value is within its range.

    Args:
        measure: Measures the neuron with the given parameters.
        targets: The published measurements to reach.
        start: Value of each free parameter at which the search starts. One outside
            its bounds is moved to the nearer bound.
        bounds: Lowest and highest value of each free parameter, above 0.
        max_evaluations: Most different parameter sets to measure.

    Returns:
        The best parameters found, whether or not they reach the targets.
    """
    names = list(bounds)
    low, high = np.log(np.array([bounds[name] for name in names])).T
    first = np.clip(np.log([start[name] for name in names]), low, high)

    tried: list[tuple[float, dict[str, float], BatteryResult]] = []
    losses: dict[tuple[float, ...], float] = {}

    def evaluate(point: np.ndarray) -> float:
        """Measure one parameter set and return its loss.

        Args:
            point: Logarithms of the parameters.

        Returns:
            The loss.

        Raises:
            _Stop: If the targets are reached or no evaluations are left.
        """
        values = np.exp(np.clip(point, low, high))
        # Rounding in the logarithm must not push a value past its bound.
        parameters = {
            name: float(np.clip(value, *bounds[name]))
            for name, value in zip(names, values, strict=True)
        }
        # Points beyond a bound share its value, which needs measuring only once.
        key = tuple(parameters.values())
        if key in losses:
            return losses[key]
        result = measure(parameters)
        loss = target_loss(targets, result)
        losses[key] = loss
        tried.append((loss, parameters, result))
        if loss == 0.0 or len(tried) >= max_evaluations:
            raise _Stop
        return loss

    step = _FIRST_STEP * (high - low)
    # Step away from the nearer bound, so that no first step is cut off.
    step = np.where(first + step <= high, step, -step)
    simplex = np.vstack([first, first + np.diag(step)])
    stop_reason: FitStopReason = "converged"
    try:
        minimize(
            evaluate,
            first,
            method="Nelder-Mead",
            options={
                "initial_simplex": simplex,
                "xatol": _PARAMETER_TOLERANCE,
                "fatol": _LOSS_TOLERANCE,
                # `evaluate` enforces the limit: it does not count repeated points.
                "maxiter": 10 * max_evaluations,
                "maxfev": np.inf,
            },
        )
    except _Stop:
        stop_reason = "evaluation_limit"
    loss, parameters, best = min(tried, key=lambda entry: entry[0])
    return FitResult(
        parameters=parameters,
        start=tried[0][2],
        best=best,
        evaluations=len(tried),
        sweep_count=sum(result.sweep_count for _, _, result in tried),
        stop_reason="targets_reached" if loss == 0.0 else stop_reason,
    )
