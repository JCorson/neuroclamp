"""Tests for the agent's protocol description tools (no simulation runs)."""

import pytest

from neuroclamp.constants import (
    FI_CURVE,
    NA_CHANNEL_ACTIVATION,
    PURKINJE,
    THALAMIC_RELAY,
)
from neuroclamp.presets import (
    NEURON_PRESET_NAMES,
    PROTOCOL_PRESET_NAMES,
    PROTOCOL_PRESETS,
)
from neuroclamp_agent import (
    ToolError,
    describe_protocol_preset,
    list_protocol_presets,
    to_jsonable,
)
from neuroclamp_agent.results import ProtocolPresetDetail


def test_list_protocol_presets_describes_every_preset() -> None:
    """Each protocol preset is listed with its mode and a description."""
    protocols = list_protocol_presets().protocols

    assert [p.name for p in protocols] == PROTOCOL_PRESET_NAMES
    for protocol in protocols:
        assert protocol.clamp_mode == PROTOCOL_PRESETS[protocol.name]["clamp_mode"]
        assert protocol.description


def test_describe_protocol_preset_applies_the_neuron_adjustment() -> None:
    """Effective values include the neuron's adjustment; base values do not."""
    detail = describe_protocol_preset(FI_CURVE, THALAMIC_RELAY)

    assert isinstance(detail, ProtocolPresetDetail)
    assert detail.base_params["post_stimulus_duration"] == 10.0
    assert detail.effective_params["post_stimulus_duration"] == 40.0


def test_describe_protocol_preset_names_blocked_channels() -> None:
    """Na+ channel activation blocks channels only once a neuron is chosen."""
    without = describe_protocol_preset(NA_CHANNEL_ACTIVATION)
    with_neuron = describe_protocol_preset(NA_CHANNEL_ACTIVATION, PURKINJE)

    assert isinstance(without, ProtocolPresetDetail)
    assert isinstance(with_neuron, ProtocolPresetDetail)
    assert without.blocked_channels is None
    assert with_neuron.blocked_channels
    assert not any(name.startswith("Na") for name in with_neuron.blocked_channels)


@pytest.mark.parametrize("neuron_preset", NEURON_PRESET_NAMES)
def test_every_adjusted_protocol_preset_converts_to_json(neuron_preset: str) -> None:
    """Each protocol preset can be described for each neuron.

    Args:
        neuron_preset: Name of a neuron preset.
    """
    for name in PROTOCOL_PRESET_NAMES:
        detail = describe_protocol_preset(name, neuron_preset)

        assert to_jsonable(detail)["ok"] is True


@pytest.mark.parametrize(
    "name, neuron_preset, error",
    [
        ("Nope", None, "unknown_protocol_preset"),
        (FI_CURVE, "Nope", "unknown_preset"),
    ],
)
def test_describe_protocol_preset_reports_unknown_names(
    name: str, neuron_preset: str | None, error: str
) -> None:
    """An unknown protocol or neuron name gives a matching error.

    Args:
        name: Protocol preset name.
        neuron_preset: Neuron preset name.
        error: Expected error code.
    """
    result = describe_protocol_preset(name, neuron_preset)

    assert isinstance(result, ToolError)
    assert result.error == error
