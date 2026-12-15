"""Tests for the agent's preset description tools (no simulation runs)."""

import pytest

from neuroclamp import nernst_potential
from neuroclamp.constants import PURKINJE, SQUID_GIANT_AXON, THALAMIC_RELAY
from neuroclamp.presets import NEURON_PRESET_NAMES, NEURON_PRESETS
from neuroclamp_agent import ToolError, describe_preset, list_presets, to_jsonable
from neuroclamp_agent.results import PresetDetail


def test_list_presets_describes_every_preset() -> None:
    """Each neuron preset is listed with a description."""
    presets = list_presets().presets

    assert [p.name for p in presets] == NEURON_PRESET_NAMES
    assert all(p.description for p in presets)


def test_describe_preset_reports_channels_and_reversals() -> None:
    """The squid axon lists its conductances and Nernst potentials."""
    detail = describe_preset(SQUID_GIANT_AXON)

    assert isinstance(detail, PresetDetail)
    channels = {ch.name: ch for ch in detail.channels}
    assert {name: ch.g_max_ms_per_cm2 for name, ch in channels.items()} == {
        "Na": 120.0,
        "K": 36.0,
        "NaL": 0.054,
        "KL": 0.246,
    }
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    assert channels["Na"].reversal_potential_mv == pytest.approx(
        nernst_potential(1, neuron.T, neuron.Na_out, neuron.Na_in)
    )


def test_describe_preset_reports_protocol_adjustments() -> None:
    """A neuron's calcium-decay tail appears in its protocol adjustments."""
    detail = describe_preset(THALAMIC_RELAY)

    assert isinstance(detail, PresetDetail)
    assert detail.protocol_adjustments["F-I Curve"]["post_stimulus_duration"] == 40.0


@pytest.mark.parametrize("preset_name", NEURON_PRESET_NAMES)
def test_preset_values_are_within_the_override_bounds(preset_name: str) -> None:
    """Every preset's own values would be accepted as overrides.

    Args:
        preset_name: Name of a neuron preset.
    """
    detail = describe_preset(preset_name)

    assert isinstance(detail, PresetDetail)
    for name, parameter in detail.overridable_parameters.items():
        assert parameter.min <= parameter.value <= parameter.max, name
    assert to_jsonable(detail)["name"] == preset_name


def test_describe_unknown_preset_lists_valid_names() -> None:
    """An unknown name gives an error that names the presets."""
    result = describe_preset("Nope")

    assert isinstance(result, ToolError)
    assert result.error == "unknown_preset"
    assert result.valid_values == tuple(NEURON_PRESET_NAMES)


def test_describe_pacemaker_separates_zero_current_and_start_voltage() -> None:
    """A pacemaker starts at its preset voltage, not at the unstable point."""
    detail = describe_preset(PURKINJE)

    assert isinstance(detail, PresetDetail)
    assert not detail.resting_stable
    assert detail.start_voltage_mv == NEURON_PRESETS[PURKINJE]().v_rest
    assert detail.zero_current_potential_mv != detail.start_voltage_mv


def test_calcium_in_is_offered_only_without_calcium_dynamics() -> None:
    """``Ca_in`` cannot be overridden where a run would ignore it."""
    squid = describe_preset(SQUID_GIANT_AXON)
    relay = describe_preset(THALAMIC_RELAY)

    assert isinstance(squid, PresetDetail)
    assert isinstance(relay, PresetDetail)
    assert "Ca_in" in squid.overridable_parameters
    assert "Ca_in" not in relay.overridable_parameters
