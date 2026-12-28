"""Tool that compares a neuron with published recordings."""

import dataclasses
from collections.abc import Mapping

from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS

from .._battery import METRIC_UNITS, Conditions, Measurement, measure
from .._overrides import apply_overrides
from .._targets import Target, TargetSet, target_sets
from ..results import TargetReport, TargetResult, TargetStatus, ToolError
from .neuron import unknown_preset


def _status(target: Target, value: float | None) -> TargetStatus:
    """Judge a measured value.

    Args:
        target: The published measurement.
        value: The neuron's value, or ``None`` when it has none.

    Returns:
        The status.
    """
    if target.informational:
        return "informational"
    if value is None:
        return "undefined"
    within = target.low <= value <= target.high
    known = target.known_deviation
    if known is None:
        return "pass" if within else "fail"
    if within:
        return "resolved_deviation"
    covered = (
        known.limit <= value < target.low
        if known.limit < target.low
        else target.high < value <= known.limit
    )
    return "known_deviation" if covered else "fail"


def _result(target: Target, measurement: Measurement) -> TargetResult:
    """Combine a target with the neuron's measurement.

    Args:
        target: The published measurement.
        measurement: The neuron's measurement of the same metric.

    Returns:
        The comparison.
    """
    status = _status(target, measurement.value)
    return TargetResult(
        metric=target.metric,
        status=status,
        value=measurement.value,
        low=target.low,
        high=target.high,
        published_mean=target.mean,
        published_sd=target.sd,
        cell_count=target.n,
        unit=METRIC_UNITS[target.metric],
        undefined_reason=measurement.undefined_reason,
        note=target.note,
        known_deviation=target.known_deviation if status == "known_deviation" else None,
    )


def resolve_targets(
    neuron_preset: object, overrides: object, argument: str
) -> tuple[Neuron, TargetSet, Conditions] | ToolError:
    """Return the neuron, its targets and the conditions to measure it under.

    Args:
        neuron_preset: Neuron preset name.
        overrides: Neuron parameters to replace, or ``None``.
        argument: Name of the tool's argument that gave the overrides, for errors.

    Returns:
        The changed neuron, the preset's targets, and the paper's conditions with
        the temperature replaced if ``T`` is overridden; or an error.
    """
    if not isinstance(neuron_preset, str) or neuron_preset not in NEURON_PRESETS:
        return unknown_preset(str(neuron_preset))
    if overrides is not None and not isinstance(overrides, Mapping):
        return ToolError(
            "invalid_argument", f"{argument} must map parameter names to numbers."
        )
    targets = target_sets().get(neuron_preset)
    if targets is None:
        return ToolError(
            "no_targets",
            f"{neuron_preset!r} has no published targets yet.",
            tuple(target_sets()),
        )
    neuron = apply_overrides(NEURON_PRESETS[neuron_preset](), overrides or {})
    if isinstance(neuron, ToolError):
        return neuron
    conditions = targets.conditions
    if overrides and "T" in overrides:
        conditions = dataclasses.replace(conditions, temperature=neuron.T)
    return neuron, targets, conditions


def check_targets(
    neuron_preset: str, parameter_overrides: dict[str, float] | None = None
) -> TargetReport | ToolError:
    """Compare a neuron preset with published recordings of the same cell type.

    Measures the preset with a fixed set of protocols that follow the paper's
    methods, at its recording temperature instead of the preset's 37 °C, and
    judges each value against the paper's mean ± 2 SD.  Other tools simulate at
    37 °C, so their values differ unless you override T.  Use this tool to
    see how realistic a preset is, or what a parameter change does to that.  To
    answer a question about one property, run a protocol and analyze it instead.
    The runs are not stored, so there is no run_id.

    Each status is "pass", "fail", "known_deviation" (outside the range for a
    recorded reason, and no further out than recorded), "resolved_deviation"
    (such a value is now inside), "undefined" (the neuron has no such value) or
    "informational" (depends on cell size, so do not judge it by the range).  A
    result without a value gives the undefined_reason.  The reason of a known
    deviation describes the preset without parameter changes.

    Args:
        neuron_preset: Neuron preset name, as returned by ``list_presets``.
        parameter_overrides: Neuron parameters to replace, keyed as in the
            ``overridable_parameters`` of ``describe_preset``.  ``T`` replaces
            the recording temperature.

    Returns:
        The source and one result per published measurement; or an error, which
        lists the presets that have targets when this one has none.
    """
    resolved = resolve_targets(
        neuron_preset, parameter_overrides, "parameter_overrides"
    )
    if isinstance(resolved, ToolError):
        return resolved
    neuron, targets, conditions = resolved
    overrides = parameter_overrides or {}
    battery = measure(neuron, conditions, (t.metric for t in targets.targets))
    return TargetReport(
        neuron_preset=neuron_preset,
        parameter_overrides={k: float(v) for k, v in overrides.items()},
        source=targets.source,
        temperature=conditions.temperature,
        results=tuple(
            _result(target, battery.measurements[target.metric])
            for target in targets.targets
        ),
        sweep_count=battery.sweep_count,
    )
