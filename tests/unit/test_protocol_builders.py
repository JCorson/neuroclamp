"""Tests for neuroclamp.protocols.builders and build_protocol_from_preset."""

from collections.abc import Callable

import numpy as np
import pytest

import neuroclamp
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    FI_CURVE,
    INACTIVATION_PROTOCOL,
    IV_CURVE,
    NOISE_PROTOCOL,
    PULSE_TRAIN_PROTOCOL,
    RAMP_PROTOCOL,
    REPETITIVE_FIRING,
    SINUSOIDAL_PROTOCOL,
    STEP_PROTOCOL,
)
from neuroclamp.presets import (
    NEURON_PRESET_NAMES,
    PROTOCOL_PRESETS,
    resolve_protocol_preset,
)
from neuroclamp.protocols import ClampProtocol
from neuroclamp.protocols.builders import (
    build_current_protocol,
    build_voltage_protocol,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLING_FREQUENCY = 10_000.0  # Hz


def _is_valid_protocol_array(result: np.ndarray) -> bool:
    """Return True if result is a non-empty 2-D finite ndarray."""
    return (
        isinstance(result, np.ndarray)
        and result.ndim == 2
        and result.size > 0
        and bool(np.all(np.isfinite(result)))
    )


# ---------------------------------------------------------------------------
# build_current_protocol — core import
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "protocol_type",
    [
        STEP_PROTOCOL,
        RAMP_PROTOCOL,
        PULSE_TRAIN_PROTOCOL,
        SINUSOIDAL_PROTOCOL,
        CHIRP_PROTOCOL,
        NOISE_PROTOCOL,
    ],
)
def test_current_protocol_types(protocol_type: str) -> None:
    """Each current clamp protocol type returns a valid single-sweep list."""
    result = build_current_protocol(
        protocol_type=protocol_type,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result)
    assert result.shape[0] == 1


@pytest.mark.parametrize(
    "protocol_type",
    [STEP_PROTOCOL, RAMP_PROTOCOL, PULSE_TRAIN_PROTOCOL],
)
def test_voltage_protocol_types(protocol_type: str) -> None:
    """Each voltage clamp protocol type returns a valid single-sweep list."""
    result = build_voltage_protocol(
        protocol_type=protocol_type,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result)
    assert result.shape[0] == 1


@pytest.mark.parametrize(
    ("builder", "protocol_type", "baseline", "whole_number", "levels"),
    [
        pytest.param(
            build_current_protocol,
            STEP_PROTOCOL,
            "holding_current",
            -1,
            {"min_stimulus": -2.0, "max_stimulus": -0.4, "stimulus_step": 0.4},
            id="current-step",
        ),
        pytest.param(
            build_current_protocol,
            RAMP_PROTOCOL,
            "start_current",
            0,
            {"end_current": 2.5},
            id="current-ramp",
        ),
        pytest.param(
            build_voltage_protocol,
            STEP_PROTOCOL,
            "holding_voltage",
            -70,
            {"min_stimulus": -62.5, "max_stimulus": -62.5},
            id="voltage-step",
        ),
        pytest.param(
            build_voltage_protocol,
            RAMP_PROTOCOL,
            "holding_voltage",
            -70,
            {"start_voltage": -70.5, "end_voltage": 40.25},
            id="voltage-ramp",
        ),
        pytest.param(
            build_voltage_protocol,
            PULSE_TRAIN_PROTOCOL,
            "holding_voltage",
            -70,
            {"pulse_amplitude": 20.5},
            id="voltage-pulse-train",
        ),
    ],
)
def test_whole_number_baseline_gives_the_same_stimulus_as_a_float(
    builder: Callable[..., ClampProtocol],
    protocol_type: str,
    baseline: str,
    whole_number: int,
    levels: dict[str, float],
) -> None:
    """A baseline given as an int keeps the fractional levels of the stimulus."""
    from_int = builder(protocol_type, **{baseline: whole_number}, **levels)
    from_float = builder(protocol_type, **{baseline: float(whole_number)}, **levels)
    np.testing.assert_array_equal(from_int.stimulus, from_float.stimulus)


# ---------------------------------------------------------------------------
# build_voltage_protocol — "Inactivation" two-pulse protocol
# ---------------------------------------------------------------------------


def _inactivation_protocol() -> tuple[np.ndarray, float, float, float, list[float]]:
    """Build a small Inactivation protocol and return it with its parameters.

    Returns:
        A 5-tuple ``(arrays, pre_ms, stim_ms, post_ms, prepulses)`` where
        ``arrays`` has shape ``(5, n_samples)``, the durations are in ms and
        ``prepulses`` lists the five conditioning prepulse voltages in mV.
    """
    pre_ms, stim_ms, post_ms = 50.0, 10.0, 5.0
    min_v, max_v, step_v = -100.0, -20.0, 20.0
    arrays = build_voltage_protocol(
        protocol_type=INACTIVATION_PROTOCOL,
        sampling_frequency=SAMPLING_FREQUENCY,
        pre_stimulus_duration=pre_ms,
        stimulus_duration=stim_ms,
        post_stimulus_duration=post_ms,
        min_stimulus=min_v,
        max_stimulus=max_v,
        stimulus_step=step_v,
        test_pulse_voltage=0.0,
    ).stimulus
    n_steps = round((max_v - min_v) / step_v) + 1
    return arrays, pre_ms, stim_ms, post_ms, list(np.linspace(min_v, max_v, n_steps))


def test_build_voltage_protocol_inactivation_shape() -> None:
    """The Inactivation protocol returns one sweep per conditioning prepulse."""
    arrays, *_ = _inactivation_protocol()
    assert _is_valid_protocol_array(arrays)
    assert arrays.shape[0] == 5


def test_build_voltage_protocol_inactivation_holding_varies_step_fixed() -> None:
    """Each sweep holds at its prepulse and steps to the fixed test pulse."""
    arrays, pre_ms, stim_ms, _post_ms, prepulses = _inactivation_protocol()
    # Sample indices comfortably inside the prepulse, test-pulse and tail.
    i_prepulse = int(0.5 * pre_ms * 1e-3 * SAMPLING_FREQUENCY)
    i_test = int((pre_ms + 0.5 * stim_ms) * 1e-3 * SAMPLING_FREQUENCY)
    i_tail = int((pre_ms + stim_ms + 1.0) * 1e-3 * SAMPLING_FREQUENCY)
    for row, prepulse in zip(arrays, prepulses):
        assert row[i_prepulse] == pytest.approx(prepulse)
        assert row[i_test] == pytest.approx(0.0)
        assert row[i_tail] == pytest.approx(prepulse)


def test_build_voltage_protocol_inactivation_requires_prepulse_range() -> None:
    """A missing prepulse range (min == max) is rejected."""
    with pytest.raises(ValueError, match="prepulse range"):
        build_voltage_protocol(
            protocol_type=INACTIVATION_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=-80.0,
            max_stimulus=-80.0,
            stimulus_step=10.0,
        ).stimulus


def test_build_voltage_protocol_inactivation_requires_positive_step() -> None:
    """A zero step over a prepulse range is rejected."""
    with pytest.raises(ValueError, match="stimulus_step"):
        build_voltage_protocol(
            protocol_type=INACTIVATION_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=-100.0,
            max_stimulus=-20.0,
            stimulus_step=0.0,
        ).stimulus


def test_build_voltage_protocol_inactivation_rejects_min_gt_max() -> None:
    """A prepulse range with min > max is rejected."""
    with pytest.raises(ValueError, match="min_stimulus"):
        build_voltage_protocol(
            protocol_type=INACTIVATION_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=-20.0,
            max_stimulus=-100.0,
            stimulus_step=10.0,
        ).stimulus


def test_build_protocol_from_preset_steady_state_inactivation() -> None:
    """The Steady-State Inactivation preset builds a valid multi-sweep protocol."""
    result = neuroclamp.build_protocol_from_preset(
        neuroclamp.constants.STEADY_STATE_INACTIVATION,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result)
    assert result.shape[0] > 1


# ---------------------------------------------------------------------------
# build_protocol_from_preset — exported from neuroclamp top-level
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", list(PROTOCOL_PRESETS.keys()))
def test_build_protocol_from_preset_base(preset_name: str) -> None:
    """Each preset produces a valid protocol list when called with no neuron preset."""
    result = neuroclamp.build_protocol_from_preset(
        preset_name,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result), (
        f"Preset '{preset_name}' produced an invalid protocol list"
    )


@pytest.mark.parametrize("neuron_name", NEURON_PRESET_NAMES)
def test_build_protocol_from_preset_repetitive_firing_with_neuron(
    neuron_name: str,
) -> None:
    """Repetitive Firing preset with every neuron preset returns a valid protocol."""
    result = neuroclamp.build_protocol_from_preset(
        REPETITIVE_FIRING,
        neuron_preset=neuron_name,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result)


def test_build_protocol_from_preset_overrides_applied() -> None:
    """Caller overrides take precedence over the preset values."""
    result = neuroclamp.build_protocol_from_preset(
        ACTION_POTENTIAL,
        sampling_frequency=SAMPLING_FREQUENCY,
        min_stimulus=5.0,
        max_stimulus=5.0,
    ).stimulus
    assert _is_valid_protocol_array(result)
    assert result.shape[0] == 1


def test_build_protocol_from_preset_multi_sweep() -> None:
    """F-I Curve preset produces multiple sweeps."""
    result = neuroclamp.build_protocol_from_preset(
        FI_CURVE,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result)
    assert result.shape[0] > 1


def test_build_protocol_from_preset_voltage_clamp() -> None:
    """I-V Curve preset (voltage clamp) produces multiple sweeps."""
    result = neuroclamp.build_protocol_from_preset(
        IV_CURVE,
        sampling_frequency=SAMPLING_FREQUENCY,
    ).stimulus
    assert _is_valid_protocol_array(result)
    assert result.shape[0] > 1


def test_build_protocol_from_preset_unknown_raises() -> None:
    """Passing an unknown preset name raises KeyError."""
    with pytest.raises(KeyError, match="Unknown protocol preset"):
        neuroclamp.build_protocol_from_preset("NonExistentPreset").stimulus


def test_noise_protocol_is_reproducible_with_a_seed() -> None:
    """The same seed gives the same noise, and another seed does not."""
    first = build_current_protocol(NOISE_PROTOCOL, 40_000.0, seed=7).stimulus
    second = build_current_protocol(NOISE_PROTOCOL, 40_000.0, seed=7).stimulus
    other = build_current_protocol(NOISE_PROTOCOL, 40_000.0, seed=8).stimulus

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_resolve_protocol_preset_applies_adjustment_then_overrides() -> None:
    """A neuron's adjustment replaces base values and an override replaces both."""
    base = PROTOCOL_PRESETS[REPETITIVE_FIRING]
    adjusted = resolve_protocol_preset(REPETITIVE_FIRING, neuroclamp.constants.TRN)
    overridden = resolve_protocol_preset(
        REPETITIVE_FIRING, neuroclamp.constants.TRN, max_stimulus=1.25
    )

    adjustment = neuroclamp.NEURON_PROTOCOL_ADJUSTMENTS[neuroclamp.constants.TRN][
        REPETITIVE_FIRING
    ]
    assert adjusted == {**base, **adjustment}
    assert overridden == {**adjusted, "max_stimulus": 1.25}


@pytest.mark.parametrize(
    "name",
    [
        name
        for name, preset in PROTOCOL_PRESETS.items()
        if preset["clamp_mode"] == CURRENT_CLAMP
        and preset["protocol_type"] == STEP_PROTOCOL
    ],
)
def test_every_current_step_preset_sets_its_holding_current(name: str) -> None:
    """Each current-step preset states its hold, so loading it replaces the last one.

    The web app keeps any field that a preset leaves out.

    Args:
        name: Name of a current-clamp Step protocol preset.
    """
    assert "holding_current" in PROTOCOL_PRESETS[name]
