"""Bounds on the neuron parameters a run may override, and how to apply them."""

import dataclasses
import math
from collections.abc import Mapping

from neuroclamp import NEURON_PARAMETER_RANGES, Neuron

from .results import ParameterRange, ToolError

#: Largest maximal conductance accepted for any channel, in mS/cm².  It is
#: wider than the web app's sliders, so that an experiment can go beyond them.
G_MAX_CEILING: float = 1000.0


def overridable_parameters(neuron: Neuron) -> dict[str, ParameterRange]:
    """List the parameters of *neuron* that a run can override.

    Args:
        neuron: A preset neuron.

    Returns:
        The scalar parameters and one ``g_<channel name>`` per channel, each
        with its current value and bounds.  ``Ca_in`` is left out for a neuron
        with Ca²⁺ dynamics, whose runs compute the intracellular concentration
        instead of reading it.
    """
    parameters = {
        name: ParameterRange(float(getattr(neuron, name)), low, high, unit)
        for name, (low, high, unit) in NEURON_PARAMETER_RANGES.items()
        if name != "Ca_in" or neuron.calcium_dynamics is None
    }
    for channel in neuron.channels:
        parameters[f"g_{channel.name}"] = ParameterRange(
            float(channel.g_max), 0.0, G_MAX_CEILING, "mS/cm²"
        )
    return parameters


def apply_overrides(
    neuron: Neuron, overrides: Mapping[str, float]
) -> Neuron | ToolError:
    """Return a copy of *neuron* with parameters replaced.

    Reversal potentials are derived from the concentrations and temperature of
    the copy, so they follow the overrides.

    Args:
        neuron: The neuron to copy.
        overrides: New absolute values, keyed as in
            :func:`overridable_parameters`.

    Returns:
        The new neuron, or a :class:`~neuroclamp_agent.results.ToolError` for an
        unknown name or an unacceptable value.
    """
    parameters = overridable_parameters(neuron)
    for name, value in overrides.items():
        if name not in parameters:
            return ToolError(
                "unknown_parameter",
                f"This neuron has no parameter {name!r}.",
                tuple(parameters),
            )
        allowed = parameters[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not allowed.min <= value <= allowed.max
        ):
            return ToolError(
                "out_of_range",
                f"{name} must be a number from {allowed.min:g} to "
                f"{allowed.max:g} {allowed.unit}, got {value!r}.",
            )

    channels = tuple(
        dataclasses.replace(channel, g_max=float(overrides[f"g_{channel.name}"]))
        if f"g_{channel.name}" in overrides
        else channel
        for channel in neuron.channels
    )
    scalars = {
        name: float(value)
        for name, value in overrides.items()
        if name in NEURON_PARAMETER_RANGES
    }
    return dataclasses.replace(neuron, channels=channels, **scalars)
