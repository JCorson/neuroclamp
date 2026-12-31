"""Tests for neuroclamp.protocols.builders.

These tests call build_current_protocol and build_voltage_protocol directly,
requiring no Reflex runtime.
"""

from typing import Any

import numpy as np
import pytest

from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    NOISE_PROTOCOL,
    PULSE_TRAIN_PROTOCOL,
    RAMP_PROTOCOL,
    SINUSOIDAL_PROTOCOL,
    STEP_PROTOCOL,
)
from neuroclamp.presets import PROTOCOL_PRESETS
from neuroclamp.protocols.builders import (
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp.protocols.common import _step_levels

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLING_FREQUENCY = 10000.0  # Hz — matches UI default


def _is_valid_protocol_array(result: np.ndarray) -> bool:
    """Return True if result is a non-empty 2-D finite ndarray."""
    return (
        isinstance(result, np.ndarray)
        and result.ndim == 2
        and result.size > 0
        and bool(np.all(np.isfinite(result)))
    )


# ---------------------------------------------------------------------------
# Parametrised: one test per CC protocol type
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
def test_current_protocol_returns_valid_list(protocol_type: str) -> None:
    """Each current clamp protocol returns a single-element list with a valid array."""
    result = build_current_protocol(
        protocol_type=protocol_type,
        sampling_frequency=SAMPLING_FREQUENCY,
        pre_stimulus_duration=5.0,
        stimulus_duration=40.0,
        post_stimulus_duration=5.0,
    ).stimulus
    assert _is_valid_protocol_array(result), (
        f"Protocol '{protocol_type}' returned an invalid protocol list"
    )
    assert result.shape[0] == 1


# ---------------------------------------------------------------------------
# Parametrised: one test per VC protocol type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "protocol_type",
    [STEP_PROTOCOL, RAMP_PROTOCOL, PULSE_TRAIN_PROTOCOL],
)
def test_single_sweep_voltage_protocol_returns_valid_list(protocol_type: str) -> None:
    """Single-sweep voltage protocols return a one-element list with a valid array."""
    result = build_voltage_protocol(
        protocol_type=protocol_type,
        sampling_frequency=SAMPLING_FREQUENCY,
        pre_stimulus_duration=5.0,
        stimulus_duration=10.0,
        post_stimulus_duration=5.0,
    ).stimulus
    assert _is_valid_protocol_array(result), (
        f"Protocol '{protocol_type}' returned an invalid protocol list"
    )
    assert result.shape[0] == 1


def test_step_multi_sweep_returns_list_per_current_level() -> None:
    """Step with a range returns one (array, label) pair per current level."""
    result = build_current_protocol(
        protocol_type=STEP_PROTOCOL,
        sampling_frequency=SAMPLING_FREQUENCY,
        pre_stimulus_duration=5.0,
        stimulus_duration=40.0,
        post_stimulus_duration=5.0,
        min_stimulus=0.0,
        max_stimulus=10.0,
        stimulus_step=5.0,
    ).stimulus
    # 0 to 10 in steps of 5 → [0, 5, 10] = 3 sweeps
    assert _is_valid_protocol_array(result)
    assert result.shape[0] == 3


def test_step_multi_sweep_voltage_returns_list_per_voltage_level() -> None:
    """Step with a voltage range returns one (array, label) pair per voltage step."""
    result = build_voltage_protocol(
        protocol_type=STEP_PROTOCOL,
        sampling_frequency=SAMPLING_FREQUENCY,
        pre_stimulus_duration=5.0,
        stimulus_duration=20.0,
        post_stimulus_duration=5.0,
        min_stimulus=-40.0,
        max_stimulus=40.0,
        stimulus_step=20.0,
    ).stimulus
    # -40 to +40 in steps of 20 → [-40, -20, 0, +20, +40] = 5 sweeps
    assert _is_valid_protocol_array(result)
    assert result.shape[0] == 5


def test_step_single_via_equal_range_returns_single_sweep() -> None:
    """Step with min == max returns a single-element list regardless of step value."""
    result = build_current_protocol(
        protocol_type=STEP_PROTOCOL,
        sampling_frequency=SAMPLING_FREQUENCY,
        min_stimulus=10.0,
        max_stimulus=10.0,
        stimulus_step=5.0,
    ).stimulus
    assert result.shape[0] == 1


def test_voltage_step_single_via_equal_range_returns_single_sweep() -> None:
    """Voltage Step with min == max returns a single-element list regardless of step."""
    result = build_voltage_protocol(
        protocol_type=STEP_PROTOCOL,
        sampling_frequency=SAMPLING_FREQUENCY,
        min_stimulus=-40.0,
        max_stimulus=-40.0,
        stimulus_step=10.0,
    ).stimulus
    assert result.shape[0] == 1


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------


def test_unknown_current_protocol_raises() -> None:
    """Unrecognized CC protocol type raises ValueError."""
    with pytest.raises(ValueError, match="Unknown current protocol"):
        build_current_protocol(
            protocol_type="BadType",
            sampling_frequency=SAMPLING_FREQUENCY,
        ).stimulus


def test_unknown_voltage_protocol_raises() -> None:
    """Unrecognized VC protocol type raises ValueError."""
    with pytest.raises(ValueError, match="Unknown voltage protocol"):
        build_voltage_protocol(
            protocol_type="BadType",
            sampling_frequency=SAMPLING_FREQUENCY,
        ).stimulus


def test_current_pulse_width_ge_interval_raises() -> None:
    """pulse_width >= pulse_interval raises ValueError for Pulse Train."""
    with pytest.raises(ValueError, match="pulse_width"):
        build_current_protocol(
            protocol_type=PULSE_TRAIN_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            pulse_width=5.0,
            pulse_interval=5.0,
        ).stimulus


def test_voltage_pulse_width_ge_interval_raises() -> None:
    """pulse_width >= pulse_interval raises ValueError for Voltage Pulse Train."""
    with pytest.raises(ValueError, match="pulse_width"):
        build_voltage_protocol(
            protocol_type=PULSE_TRAIN_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            pulse_width=5.0,
            pulse_interval=5.0,
        ).stimulus


def test_current_step_zero_with_range_raises() -> None:
    """Step=0.0 with min != max raises ValueError for current clamp Step."""
    with pytest.raises(ValueError, match="stimulus_step must be > 0"):
        build_current_protocol(
            protocol_type=STEP_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=0.0,
            max_stimulus=10.0,
            stimulus_step=0.0,
        ).stimulus


def test_current_min_gt_max_raises() -> None:
    """min_stimulus > max_stimulus raises ValueError for current clamp Step."""
    with pytest.raises(ValueError, match="min_stimulus"):
        build_current_protocol(
            protocol_type=STEP_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=20.0,
            max_stimulus=10.0,
            stimulus_step=5.0,
        ).stimulus


def test_current_negative_step_raises() -> None:
    """Negative stimulus_step raises ValueError for current clamp Step."""
    with pytest.raises(ValueError, match="stimulus_step must be >= 0"):
        build_current_protocol(
            protocol_type=STEP_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=0.0,
            max_stimulus=10.0,
            stimulus_step=-1.0,
        ).stimulus


def test_voltage_step_zero_with_range_raises() -> None:
    """Step=0.0 with min != max raises ValueError for voltage clamp Step."""
    with pytest.raises(ValueError, match="stimulus_step must be > 0"):
        build_voltage_protocol(
            protocol_type=STEP_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=-40.0,
            max_stimulus=40.0,
            stimulus_step=0.0,
        ).stimulus


def test_voltage_min_gt_max_raises() -> None:
    """min_stimulus > max_stimulus raises ValueError for voltage clamp Step."""
    with pytest.raises(ValueError, match="min_stimulus"):
        build_voltage_protocol(
            protocol_type=STEP_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=40.0,
            max_stimulus=-40.0,
            stimulus_step=10.0,
        ).stimulus


def test_voltage_negative_step_raises() -> None:
    """Negative stimulus_step raises ValueError for voltage clamp Step."""
    with pytest.raises(ValueError, match="stimulus_step must be >= 0"):
        build_voltage_protocol(
            protocol_type=STEP_PROTOCOL,
            sampling_frequency=SAMPLING_FREQUENCY,
            min_stimulus=-40.0,
            max_stimulus=40.0,
            stimulus_step=-5.0,
        ).stimulus


# ---------------------------------------------------------------------------
# Preset integration: each preset produces valid output from its builder
# ---------------------------------------------------------------------------


_NON_BUILDER_KEYS = {"clamp_mode", "protocol_type", "sampling_frequency"}


@pytest.mark.parametrize("preset_name", list(PROTOCOL_PRESETS.keys()))
def test_preset_produces_valid_protocol(preset_name: str) -> None:
    """For each preset, building the corresponding protocol returns a valid list."""
    config = PROTOCOL_PRESETS[preset_name]
    mode = config.get("clamp_mode", CURRENT_CLAMP)
    protocol_type = config.get("protocol_type", STEP_PROTOCOL)
    sampling_frequency = float(config.get("sampling_frequency", SAMPLING_FREQUENCY))
    kwargs: dict[str, Any] = {
        k: float(v)
        for k, v in config.items()
        if k not in _NON_BUILDER_KEYS and isinstance(v, (int, float))
    }

    if mode == CURRENT_CLAMP:
        result = build_current_protocol(
            protocol_type=protocol_type,
            sampling_frequency=sampling_frequency,
            **kwargs,
        ).stimulus
    else:
        result = build_voltage_protocol(
            protocol_type=protocol_type,
            sampling_frequency=sampling_frequency,
            **kwargs,
        ).stimulus

    assert _is_valid_protocol_array(result), (
        f"Preset '{preset_name}' produced an invalid protocol list"
    )


def test_step_levels_single_sweep() -> None:
    """Equal bounds give one level, whatever the step."""
    np.testing.assert_array_equal(_step_levels(5.0, 5.0, 0.0), [5.0])
    np.testing.assert_array_equal(_step_levels(5.0, 5.0, 2.0), [5.0])


def test_step_levels_family_ends_on_max() -> None:
    """A family runs from min to max inclusive, rounding a non-exact range."""
    np.testing.assert_allclose(_step_levels(0.0, 20.0, 5.0), [0, 5, 10, 15, 20])
    levels = _step_levels(0.0, 10.0, 3.0)
    assert len(levels) == 4
    assert levels[-1] == pytest.approx(10.0)


def test_step_levels_match_built_sweeps() -> None:
    """Each built Step sweep plateaus at the matching level."""
    levels = _step_levels(-10.0, 20.0, 7.5)
    stimulus = build_current_protocol(
        STEP_PROTOCOL,
        SAMPLING_FREQUENCY,
        min_stimulus=-10.0,
        max_stimulus=20.0,
        stimulus_step=7.5,
    ).stimulus
    mid = int(25.0 * SAMPLING_FREQUENCY / 1000.0)
    np.testing.assert_array_equal(stimulus[:, mid], levels)
