"""Tools that describe the protocol presets."""

from typing import Any

from neuroclamp.presets import (
    NEURON_PRESETS,
    PROTOCOL_CHANNEL_BLOCKS,
    PROTOCOL_PRESETS,
    resolve_protocol_preset,
)

from ..results import (
    ProtocolPresetDetail,
    ProtocolPresetInfo,
    ProtocolPresetList,
    ToolError,
)
from .presets import unknown_preset

_DESCRIPTIONS: dict[str, str] = {
    "Action Potential": "One current step that fires an action potential.",
    "Subthreshold Response": "One small current step for the passive response.",
    "Repetitive Firing": "One long current step to observe firing and adaptation.",
    "F-I Curve": "A family of current steps for firing rate against current.",
    "Hyperpolarization Steps": "Negative current steps to reveal sag and rebound.",
    "I-V Curve": "A family of voltage steps for current against voltage.",
    "Na+ Channel Activation": "Voltage steps with every non-Na⁺ channel blocked.",
    "Steady-State Inactivation": "Conditioning prepulses then a fixed test pulse.",
    "Frequency Response": "A chirp current for impedance and resonance.",
}


def unknown_protocol_preset(name: str) -> ToolError:
    """Build the error for a protocol preset that does not exist.

    Args:
        name: The name that was asked for.

    Returns:
        An error listing the valid names.
    """
    return ToolError(
        "unknown_protocol_preset",
        f"Unknown protocol preset {name!r}.",
        tuple(PROTOCOL_PRESETS),
    )


def _builder_params(config: dict[str, Any]) -> dict[str, float]:
    """Keep the builder values of a protocol configuration.

    Args:
        config: A protocol preset, possibly merged with adjustments.

    Returns:
        The configuration without its mode and waveform type, as floats.
    """
    return {
        key: float(value)
        for key, value in config.items()
        if key not in ("clamp_mode", "protocol_type")
    }


def list_protocol_presets() -> ProtocolPresetList:
    """List the protocol presets that can be run.

    Returns:
        Each preset's name, clamp mode, waveform type and description.
    """
    return ProtocolPresetList(
        tuple(
            ProtocolPresetInfo(
                name,
                config["clamp_mode"],
                config["protocol_type"],
                _DESCRIPTIONS[name],
            )
            for name, config in PROTOCOL_PRESETS.items()
        )
    )


def describe_protocol_preset(
    name: str, neuron_preset: str | None = None
) -> ProtocolPresetDetail | ToolError:
    """Describe a protocol preset, optionally as adjusted for one neuron.

    Args:
        name: Protocol preset name, as returned by ``list_protocol_presets``.
        neuron_preset: Neuron preset whose adjustments to apply.

    Returns:
        The preset's values, the values a run on that neuron uses and the
        channels it blocks; or an error for an unknown name.
    """
    if not isinstance(name, str) or name not in PROTOCOL_PRESETS:
        return unknown_protocol_preset(name)
    if neuron_preset is not None and (
        not isinstance(neuron_preset, str) or neuron_preset not in NEURON_PRESETS
    ):
        return unknown_preset(neuron_preset)
    base = PROTOCOL_PRESETS[name]
    block = PROTOCOL_CHANNEL_BLOCKS.get(name)
    blocked: tuple[str, ...] | None = ()
    if block is not None:
        blocked = (
            None if neuron_preset is None else block(NEURON_PRESETS[neuron_preset]())
        )
    return ProtocolPresetDetail(
        name=name,
        clamp_mode=base["clamp_mode"],
        protocol_type=base["protocol_type"],
        description=_DESCRIPTIONS[name],
        base_params=_builder_params(base),
        neuron_preset=neuron_preset,
        effective_params=_builder_params(resolve_protocol_preset(name, neuron_preset)),
        blocked_channels=blocked,
    )
