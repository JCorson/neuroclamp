"""Tools that describe the neuron presets."""

from neuroclamp import find_starting_point
from neuroclamp.channels import IonChannel, NernstSpec
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS, NEURON_PROTOCOL_ADJUSTMENTS

from .._overrides import overridable_parameters
from ..results import (
    CalciumDynamicsInfo,
    ChannelInfo,
    PresetDetail,
    PresetInfo,
    PresetList,
    ToolError,
)


def _description(name: str) -> str:
    """Return the one-line description of a neuron preset.

    Args:
        name: Key in ``NEURON_PRESETS``.

    Returns:
        The first line of the preset factory's docstring.
    """
    return (NEURON_PRESETS[name].__doc__ or name).strip().splitlines()[0]


def unknown_preset(name: str) -> ToolError:
    """Build the error for a neuron preset that does not exist.

    Args:
        name: The name that was asked for.

    Returns:
        An error listing the valid names.
    """
    return ToolError(
        "unknown_preset", f"Unknown neuron preset {name!r}.", tuple(NEURON_PRESETS)
    )


def _channel_info(channel: IonChannel, neuron: Neuron) -> ChannelInfo:
    """Describe one channel.

    Args:
        channel: The channel.
        neuron: The neuron that sets its reversal potential.

    Returns:
        The description.
    """
    spec = channel.reversal_spec
    kind = f"Nernst {spec.species.symbol}" if isinstance(spec, NernstSpec) else "GHK"
    return ChannelInfo(
        name=channel.name,
        override_key=f"g_{channel.name}",
        g_max_ms_per_cm2=float(channel.g_max),
        reversal_kind=kind,
        reversal_potential_mv=float(channel.reversal_potential(neuron)),
        carries_calcium=channel.carries_calcium,
        gating_variables=tuple(gate.name for gate in channel.gating_variables),
    )


def list_presets() -> PresetList:
    """List the neuron presets that can be simulated.

    Returns:
        Each preset's name and a one-line description.
    """
    return PresetList(
        tuple(PresetInfo(name, _description(name)) for name in NEURON_PRESETS)
    )


def describe_preset(name: str) -> PresetDetail | ToolError:
    """Describe a neuron preset's channels, membrane and starting state.

    Args:
        name: Neuron preset name, as returned by ``list_presets``.

    Returns:
        Channels with maximal conductances and reversal potentials,
        capacitance, temperature, ion concentrations, starting voltage,
        per-protocol adjustments, and the parameters a run can override; or an
        error for an unknown name.
    """
    if not isinstance(name, str) or name not in NEURON_PRESETS:
        return unknown_preset(name)
    neuron = NEURON_PRESETS[name]()
    start = find_starting_point(neuron)
    calcium = neuron.calcium_dynamics
    return PresetDetail(
        name=name,
        description=_description(name),
        channels=tuple(_channel_info(ch, neuron) for ch in neuron.channels),
        capacitance_uf_per_cm2=float(neuron.C_m),
        temperature_k=float(neuron.T),
        q10=float(neuron.Q10),
        t_ref_k=float(neuron.T_ref),
        concentrations_mm={
            field: float(getattr(neuron, field))
            for field in ("Na_out", "Na_in", "K_out", "K_in", "Ca_out", "Ca_in")
        },
        calcium_dynamics=None
        if calcium is None
        else CalciumDynamicsInfo(
            float(calcium.alpha_ca), float(calcium.tau_ca), float(calcium.ca_rest)
        ),
        zero_current_potential_mv=None
        if start.zero_current_v is None
        else float(start.zero_current_v),
        resting_stable=start.stable,
        start_voltage_mv=float(start.v),
        protocol_adjustments={
            protocol: {key: float(value) for key, value in values.items()}
            for protocol, values in NEURON_PROTOCOL_ADJUSTMENTS.get(name, {}).items()
        },
        overridable_parameters=overridable_parameters(neuron),
    )
