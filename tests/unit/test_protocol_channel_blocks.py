"""Tests for what protocol presets block and how they are described."""

from neuroclamp.channels import (
    make_ical_channel,
    make_ih_channel,
    make_inap_channel,
    make_k_channel,
    make_na_channel,
    make_na_leak_channel,
)
from neuroclamp.constants import NA_CHANNEL_ACTIVATION, SQUID_GIANT_AXON
from neuroclamp.presets import (
    NEURON_PRESETS,
    PROTOCOL_CHANNEL_BLOCKS,
    PROTOCOL_PRESET_DESCRIPTIONS,
    PROTOCOL_PRESETS,
    carries_sodium,
)


def test_carries_sodium_classifies_known_channels() -> None:
    """The predicate distinguishes Na from K, Ca, and Goldman-mixed channels."""
    assert carries_sodium(make_na_channel(g_max=1.0))  # gated Na
    assert carries_sodium(make_na_leak_channel(g_max=1.0))  # Na leak
    assert carries_sodium(make_inap_channel(g_max=1.0))  # persistent Na
    assert not carries_sodium(make_k_channel(g_max=1.0))  # gated K
    assert not carries_sodium(make_ical_channel(g_max=1.0))  # Ca
    assert not carries_sodium(make_ih_channel(g_max=1.0))  # Goldman


def test_na_channel_activation_blocks_every_non_sodium_channel() -> None:
    """Na+ channel activation leaves only the squid axon's Na⁺ currents."""
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()

    blocked = PROTOCOL_CHANNEL_BLOCKS[NA_CHANNEL_ACTIVATION](neuron)

    assert blocked == ("K", "KL")


def test_every_protocol_preset_has_a_description() -> None:
    """Each protocol preset, and only those, has a description."""
    assert PROTOCOL_PRESET_DESCRIPTIONS.keys() == PROTOCOL_PRESETS.keys()
    assert all(PROTOCOL_PRESET_DESCRIPTIONS.values())
