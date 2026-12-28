"""Tool that fits neuron parameters to published recordings."""

import sys
from collections.abc import Mapping

from .._battery import METRIC_UNITS, BatteryResult, measure
from .._fit import fit
from .._overrides import apply_overrides, overridable_parameters
from .._targets import Target
from ..results import FitReport, FittedMetric, FittedParameter, ToolError
from .targets import resolve_targets

#: Most parameter sets one call measures. Each takes up to about 0.8 s, so a call
#: ends within a few minutes. MCP clients may stop waiting after one minute, which
#: the default limit of ``fit_parameters`` stays within.
MAX_EVALUATIONS: int = 200

#: Relative distance from a bound at which a fitted value counts as stopped by it.
_AT_BOUND = 0.01


def _check_bounds(
    parameters: Mapping[str, object], free: object
) -> dict[str, tuple[float, float]] | ToolError:
    """Check the free parameters and their bounds.

    Args:
        parameters: The neuron's parameters, keyed by name.
        free: The argument.

    Returns:
        The bounds, or the error.
    """
    if not isinstance(free, Mapping) or not free:
        return ToolError(
            "invalid_argument",
            "free_parameters must map at least one parameter name to [low, high].",
        )
    bounds = {}
    for name, value in free.items():
        if name == "T":
            return ToolError(
                "invalid_argument",
                "T cannot be fitted: the neuron is simulated at the temperature of "
                "the recordings.",
            )
        if name not in parameters:
            return ToolError(
                "unknown_parameter",
                f"This neuron has no parameter {name!r}.",
                tuple(key for key in parameters if key != "T"),
            )
        if (
            not isinstance(value, list | tuple)
            or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, int | float) for v in value)
            or not 0.0 < value[0] < value[1] <= sys.float_info.max
        ):
            return ToolError(
                "invalid_argument",
                f"The bounds of {name} must be [low, high] with 0 < low < high, got "
                f"{value!r}. To remove a channel, set it to 0 in start_overrides.",
            )
        bounds[name] = (float(value[0]), float(value[1]))
    return bounds


def _select_targets(
    targets: tuple[Target, ...], metrics: object
) -> tuple[Target, ...] | ToolError:
    """Return the targets to reach.

    Args:
        targets: The preset's targets.
        metrics: The argument: names, or ``None`` for every target that is judged.

    Returns:
        The targets, or the error.
    """
    if metrics is None:
        return tuple(target for target in targets if not target.informational)
    names = tuple(target.metric for target in targets)
    if not isinstance(metrics, list | tuple) or not metrics:
        return ToolError("invalid_argument", "metrics must list metric names.", names)
    for name in metrics:
        if name not in names:
            return ToolError(
                "unknown_metric", f"This preset has no target for {name!r}.", names
            )
    return tuple(target for target in targets if target.metric in metrics)


def _fitted_metric(
    target: Target, fitted: bool, start: BatteryResult, best: BatteryResult
) -> FittedMetric:
    """Compare one metric before and after the fit.

    Args:
        target: The published measurement.
        fitted: Whether the fit tried to reach it.
        start: The measurements before the fit.
        best: The measurements after it.

    Returns:
        The comparison.
    """
    after = best.measurements[target.metric]
    in_range = after.value is not None and target.low <= after.value <= target.high
    return FittedMetric(
        metric=target.metric,
        fitted=fitted,
        before=start.measurements[target.metric].value,
        after=after.value,
        low=target.low,
        high=target.high,
        in_range=in_range if fitted or not target.informational else None,
        unit=METRIC_UNITS[target.metric],
        undefined_reason=after.undefined_reason,
        known_deviation=target.known_deviation,
    )


def fit_parameters(
    neuron_preset: str,
    free_parameters: dict[str, list[float]],
    start_overrides: dict[str, float] | None = None,
    metrics: list[str] | None = None,
    max_evaluations: int = 50,
) -> FitReport | ToolError:
    """Search for parameter values that bring a preset into its published ranges.

    A numerical optimizer changes only the parameters you free, within the bounds
    you give, until every fitted metric is in the range that ``check_targets``
    uses.  Free the few parameters that physiology says control the metrics that
    are out of range: each one more costs many simulations, and a fit that uses
    the wrong ones can be right for the wrong reason.  Several parameter sets can
    give the same metrics, so a fit is a proposal, not a measurement.  No preset
    is changed.

    Read ``check_targets`` first.  A metric with a ``known_deviation`` misses its
    range for the reason given there; if no free parameter addresses that reason,
    leave the metric out of ``metrics`` instead of forcing it into range.

    ``stop_reason`` is "targets_reached" when every fitted metric is in range (the
    others may have left theirs, so look at all of them), "evaluation_limit" when
    the search ran out of tries, or "converged" when it found nothing better.
    Neither of the last two shows that the targets cannot be reached: other
    parameters, bounds or start values may reach them.  A fitted value
    ``at_bound`` was held there by the bound.  A search that starts where a fitted
    metric has no value, such as in a neuron without a stable resting potential,
    may not find its way out; start it from a neuron that has one.

    Each try takes about half a second, up to 0.8 s.  To continue a search that
    ran out of tries, call again with the returned ``parameter_overrides`` as
    ``start_overrides``.

    Args:
        neuron_preset: Neuron preset name.  It must have published targets.
        free_parameters: Lowest and highest value of each parameter to fit, as
            ``{"g_h": [0.01, 0.5]}``, above 0 and within the bounds of the
            ``overridable_parameters`` of ``describe_preset``.  ``T`` cannot be
            fitted.
        start_overrides: Parameters to replace before the fit.  A free parameter
            starts from its value here, else from the preset's, which must be
            within its bounds; the others keep theirs.  ``T`` (in K) also replaces
            the recording temperature.
        metrics: Metrics to bring into range, by default every one that
            ``check_targets`` judges.  The others are reported but not fitted, and
            those that depend on cell size have no ``in_range``.
        max_evaluations: Most parameter sets to try, from 1 to 200.  Above about
            75, your client may stop waiting before the result arrives.

    Returns:
        The proposed overrides, each metric before and after, whether a parameter
        stopped at its bound, and what the search cost; or an error.
    """
    resolved = resolve_targets(neuron_preset, start_overrides, "start_overrides")
    if isinstance(resolved, ToolError):
        return resolved
    neuron, targets, conditions = resolved
    parameters = overridable_parameters(neuron)
    bounds = _check_bounds(parameters, free_parameters)
    if isinstance(bounds, ToolError):
        return bounds
    for end in (0, 1):
        checked = apply_overrides(neuron, {k: b[end] for k, b in bounds.items()})
        if isinstance(checked, ToolError):
            return checked
    start = {name: parameters[name].value for name in bounds}
    for name, (low, high) in bounds.items():
        if not low <= start[name] <= high:
            return ToolError(
                "out_of_range",
                f"{name} starts at {start[name]:g}, outside its bounds "
                f"[{low:g}, {high:g}]. Widen them, or set a start value within them "
                "in start_overrides.",
            )
    chosen = _select_targets(targets.targets, metrics)
    if isinstance(chosen, ToolError):
        return chosen
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, int)
        or not 1 <= max_evaluations <= MAX_EVALUATIONS
    ):
        return ToolError(
            "out_of_range",
            f"max_evaluations must be an integer from 1 to {MAX_EVALUATIONS}.",
        )

    every_metric = [target.metric for target in targets.targets]

    def measure_with(values: Mapping[str, float]) -> BatteryResult:
        """Measure the neuron with some parameters replaced.

        Args:
            values: The parameters.

        Returns:
            The measurements.
        """
        changed = apply_overrides(neuron, values)
        assert not isinstance(changed, ToolError)
        return measure(changed, conditions, every_metric)

    result = fit(measure_with, chosen, start, bounds, max_evaluations)
    return FitReport(
        neuron_preset=neuron_preset,
        parameter_overrides={
            **{k: float(v) for k, v in (start_overrides or {}).items()},
            **result.parameters,
        },
        parameters=tuple(
            FittedParameter(
                name=name,
                start=parameters[name].value,
                fitted=value,
                low=bounds[name][0],
                high=bounds[name][1],
                at_bound=value <= bounds[name][0] * (1.0 + _AT_BOUND)
                or value >= bounds[name][1] * (1.0 - _AT_BOUND),
                unit=parameters[name].unit,
            )
            for name, value in result.parameters.items()
        ),
        source=targets.source,
        temperature=conditions.temperature,
        metrics=tuple(
            _fitted_metric(target, target in chosen, result.start, result.best)
            for target in targets.targets
        ),
        stop_reason=result.stop_reason,
        evaluations=result.evaluations,
        sweep_count=result.sweep_count,
    )
