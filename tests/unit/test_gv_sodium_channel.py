"""Tests for the choice of the Na⁺ channel whose reversal a sodium g-V uses."""

import dataclasses

import pytest

from neuroclamp.analysis import gv_sodium_channel
from neuroclamp.channels import (
    IonChannel,
    carries_sodium,
    make_ih_channel,
    make_inap_channel,
    make_k_channel,
    make_na_channel,
    make_na_leak_channel,
)
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    NA_CHANNEL_ACTIVATION,
    SQUID_GIANT_AXON,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS, PROTOCOL_CHANNEL_BLOCKS


def _block(neuron: Neuron, names: tuple[str, ...]) -> Neuron:
    """Return *neuron* with the named channels' conductances set to zero.

    Args:
        neuron: The neuron to modify.
        names: Names of the channels to block.

    Returns:
        A copy of *neuron* with each named channel's ``g_max`` set to zero.
    """
    channels = tuple(
        dataclasses.replace(ch, g_max=0.0) if ch.name in names else ch
        for ch in neuron.channels
    )
    return dataclasses.replace(neuron, channels=channels)


def _first_gated_sodium(neuron: Neuron) -> IonChannel | None:
    """Return the first gated Nernst Na⁺ channel, whatever its conductance.

    Args:
        neuron: The neuron whose channels are examined.

    Returns:
        The first gated Na⁺ channel in channel order, or ``None``.
    """
    return next(
        (ch for ch in neuron.channels if carries_sodium(ch) and ch.gating_variables),
        None,
    )


def _first_unblocked_gated_sodium(neuron: Neuron) -> IonChannel | None:
    """Return the first gated Nernst Na⁺ channel with a nonzero conductance.

    Args:
        neuron: The neuron whose channels are examined.

    Returns:
        The first such channel in channel order, or ``None``.
    """
    return next(
        (
            ch
            for ch in neuron.channels
            if carries_sodium(ch) and ch.gating_variables and ch.g_max > 0
        ),
        None,
    )


@pytest.mark.parametrize("preset", list(NEURON_PRESETS))
def test_every_preset_chooses_the_transient_na_channel(preset: str) -> None:
    """Every neuron preset's sodium g-V uses its transient Na channel.

    Args:
        preset: Neuron preset name.
    """
    neuron = NEURON_PRESETS[preset]()

    chosen = gv_sodium_channel(neuron)

    assert chosen is not None
    assert chosen.name == "Na"
    assert chosen is _first_gated_sodium(neuron)
    assert chosen is _first_unblocked_gated_sodium(neuron)


@pytest.mark.parametrize("preset", list(NEURON_PRESETS))
def test_na_activation_blocks_keep_the_transient_na_channel(preset: str) -> None:
    """The Na+ Channel Activation blocks leave the Na channel chosen.

    Args:
        preset: Neuron preset name.
    """
    neuron = NEURON_PRESETS[preset]()
    blocked = _block(neuron, PROTOCOL_CHANNEL_BLOCKS[NA_CHANNEL_ACTIVATION](neuron))

    chosen = gv_sodium_channel(blocked)

    assert chosen is not None
    assert chosen.name == "Na"


@pytest.mark.parametrize("preset", list(NEURON_PRESETS))
def test_chosen_reversal_is_every_sodium_channels_reversal(preset: str) -> None:
    """Every Nernst Na⁺ channel of a neuron shares the chosen channel's E_Na.

    Args:
        preset: Neuron preset name.
    """
    neuron = NEURON_PRESETS[preset]()
    chosen = gv_sodium_channel(neuron)
    assert chosen is not None

    e_na = chosen.reversal_potential(neuron)

    for ch in neuron.channels:
        if carries_sodium(ch):
            assert ch.reversal_potential(neuron) == pytest.approx(e_na)


def test_blocked_transient_channel_falls_to_persistent_sodium() -> None:
    """With Na blocked, the cortical neuron's persistent NaP is chosen."""
    neuron = _block(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), ("Na",))

    chosen = gv_sodium_channel(neuron)

    assert chosen is not None
    assert chosen.name == "NaP"


def test_no_unblocked_gated_sodium_channel_gives_none() -> None:
    """With Na blocked, the squid axon has only the ungated NaL left."""
    neuron = _block(NEURON_PRESETS[SQUID_GIANT_AXON](), ("Na",))

    assert gv_sodium_channel(neuron) is None


def test_leak_and_goldman_channels_are_never_chosen() -> None:
    """An ungated Na⁺ leak and a Goldman Ih channel are not candidates."""
    neuron = Neuron(
        channels=(
            make_na_leak_channel(g_max=1.0),
            make_ih_channel(g_max=1.0),
            make_k_channel(g_max=36.0),
        )
    )

    assert gv_sodium_channel(neuron) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_choice_does_not_depend_on_channel_order(reverse: bool) -> None:
    """The larger-conductance channel is chosen whichever is listed first.

    Args:
        reverse: Whether to list the smaller-conductance channel first.
    """
    na = make_na_channel(g_max=1.0)
    nap = make_inap_channel(g_max=0.9)
    channels = (nap, na) if reverse else (na, nap)

    assert gv_sodium_channel(Neuron(channels=channels)) is na


def test_equal_conductances_choose_the_first_channel() -> None:
    """Of two candidates with equal ``g_max``, the first listed is chosen."""
    nap = make_inap_channel(g_max=1.0)
    na = make_na_channel(g_max=1.0)
    neuron = Neuron(channels=(nap, na))

    assert gv_sodium_channel(neuron) is nap
