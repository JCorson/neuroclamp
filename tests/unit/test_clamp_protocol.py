"""Tests for the per-type ClampProtocol records the builders return."""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from neuroclamp import (
    CURRENT_CLAMP,
    VOLTAGE_CLAMP,
    ChirpProtocol,
    ClampProtocol,
    CurrentPulseTrainProtocol,
    CurrentRampProtocol,
    CurrentStepProtocol,
    InactivationProtocol,
    NoiseProtocol,
    SinusoidalProtocol,
    VoltagePulseTrainProtocol,
    VoltageRampProtocol,
    VoltageStepProtocol,
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    CURRENT_PROTOCOLS,
    INACTIVATION_PROTOCOL,
    NOISE_PROTOCOL,
    PULSE_TRAIN_PROTOCOL,
    RAMP_PROTOCOL,
    SINUSOIDAL_PROTOCOL,
    STEP_PROTOCOL,
    VOLTAGE_PROTOCOLS,
)

FS = 10_000.0  # Hz; ms * 10 is the sample index
PRE, STIM, POST = 10.0, 30.0, 10.0
TOTAL = PRE + STIM + POST

_INACTIVATION_RANGE: dict[str, Any] = {
    "min_stimulus": -100.0,
    "max_stimulus": -40.0,
    "stimulus_step": 20.0,
}

_CURRENT_CLASSES = {
    STEP_PROTOCOL: CurrentStepProtocol,
    RAMP_PROTOCOL: CurrentRampProtocol,
    PULSE_TRAIN_PROTOCOL: CurrentPulseTrainProtocol,
    SINUSOIDAL_PROTOCOL: SinusoidalProtocol,
    CHIRP_PROTOCOL: ChirpProtocol,
    NOISE_PROTOCOL: NoiseProtocol,
}

_VOLTAGE_CLASSES = {
    STEP_PROTOCOL: VoltageStepProtocol,
    RAMP_PROTOCOL: VoltageRampProtocol,
    PULSE_TRAIN_PROTOCOL: VoltagePulseTrainProtocol,
    INACTIVATION_PROTOCOL: InactivationProtocol,
}


def _common(**overrides: Any) -> dict[str, Any]:
    """Return the timing fields every protocol record takes.

    Args:
        **overrides: Fields to replace.

    Returns:
        Keyword arguments for a protocol record.
    """
    fields: dict[str, Any] = {
        "sampling_frequency": FS,
        "pre_stimulus_duration": PRE,
        "stimulus_duration": STIM,
        "post_stimulus_duration": POST,
    }
    fields.update(overrides)
    return fields


def test_every_protocol_type_has_a_class() -> None:
    """Each protocol type name in the constants has exactly one record class."""
    assert set(_CURRENT_CLASSES) == set(CURRENT_PROTOCOLS)
    assert set(_VOLTAGE_CLASSES) == set(VOLTAGE_PROTOCOLS)


@pytest.mark.parametrize("protocol_type", CURRENT_PROTOCOLS)
def test_current_builder_returns_the_type_class(protocol_type: str) -> None:
    """The current builder returns the record class of the protocol type."""
    protocol = build_current_protocol(protocol_type, FS)
    assert type(protocol) is _CURRENT_CLASSES[protocol_type]
    assert protocol.clamp_mode == CURRENT_CLAMP
    assert protocol.protocol_type == protocol_type
    assert protocol.sampling_frequency == FS
    assert len(protocol.step_levels) == protocol.n_sweeps


@pytest.mark.parametrize("protocol_type", VOLTAGE_PROTOCOLS)
def test_voltage_builder_returns_the_type_class(protocol_type: str) -> None:
    """The voltage builder returns the record class of the protocol type."""
    kwargs = _INACTIVATION_RANGE if protocol_type == INACTIVATION_PROTOCOL else {}
    protocol = build_voltage_protocol(protocol_type, FS, **kwargs)
    assert type(protocol) is _VOLTAGE_CLASSES[protocol_type]
    assert protocol.clamp_mode == VOLTAGE_CLAMP
    assert protocol.protocol_type == protocol_type
    assert len(protocol.step_levels) == protocol.n_sweeps


def test_record_keeps_only_its_own_parameters() -> None:
    """A record has the parameters its type uses and no others."""
    protocol = build_current_protocol(RAMP_PROTOCOL, FS, end_current=5.0)
    assert isinstance(protocol, CurrentRampProtocol)
    names = {f.name for f in dataclasses.fields(protocol) if f.init}
    assert names == {
        "sampling_frequency",
        "pre_stimulus_duration",
        "stimulus_duration",
        "post_stimulus_duration",
        "start_current",
        "end_current",
    }
    assert protocol.end_current == 5.0
    assert protocol.start_current == 0.0


def test_constructing_a_record_builds_its_stimulus() -> None:
    """A record built directly has the stimulus the builder gives."""
    protocol = CurrentStepProtocol(
        **_common(), min_stimulus=0.0, max_stimulus=10.0, stimulus_step=5.0
    )
    built = build_current_protocol(
        STEP_PROTOCOL, FS, min_stimulus=0.0, max_stimulus=10.0, stimulus_step=5.0
    )
    np.testing.assert_array_equal(protocol.stimulus, built.stimulus)


def test_single_step_stimulus_is_a_rectangular_step() -> None:
    """A single current step is 0, then its amplitude over the stimulus, then 0."""
    protocol = build_current_protocol(
        STEP_PROTOCOL, FS, min_stimulus=3.0, max_stimulus=3.0
    )
    sweep = protocol.stimulus[0]
    t = protocol.time_ms
    assert sweep.shape == (int(TOTAL * FS / 1000.0) + 1,)
    np.testing.assert_array_equal(sweep[t < PRE], 0.0)
    np.testing.assert_array_equal(sweep[(t >= PRE) & (t <= PRE + STIM)], 3.0)
    np.testing.assert_array_equal(sweep[t > PRE + STIM], 0.0)
    assert protocol.step_levels == (3.0,)


def test_current_step_family_levels_and_window() -> None:
    """A current Step family reports each step amplitude and the step window."""
    protocol = build_current_protocol(
        STEP_PROTOCOL, FS, min_stimulus=0.0, max_stimulus=20.0, stimulus_step=5.0
    )
    assert protocol.step_levels == pytest.approx((0.0, 5.0, 10.0, 15.0, 20.0))
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    mid = int((PRE + STIM / 2) * FS / 1000)
    np.testing.assert_array_equal(protocol.stimulus[:, mid], protocol.step_levels)


def test_voltage_step_family_levels_exclude_holding() -> None:
    """A voltage Step family reports the step voltages, not the holding voltage."""
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
        FS,
        holding_voltage=-80.0,
        min_stimulus=-60.0,
        max_stimulus=0.0,
        stimulus_step=30.0,
    )
    assert isinstance(protocol, VoltageStepProtocol)
    assert protocol.step_levels == pytest.approx((-60.0, -30.0, 0.0))
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    assert protocol.holding_voltage == -80.0


@pytest.mark.parametrize("builder", [build_current_protocol, build_voltage_protocol])
def test_ramp_has_no_levels(builder: Any) -> None:
    """A Ramp in either mode has no step level and spans the ramp window."""
    protocol = builder(RAMP_PROTOCOL, FS)
    assert protocol.step_levels == (None,)
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)


@pytest.mark.parametrize(
    "protocol_type", [SINUSOIDAL_PROTOCOL, CHIRP_PROTOCOL, NOISE_PROTOCOL]
)
def test_filling_waveform_windows(protocol_type: str) -> None:
    """Sinusoidal, Chirp and Noise span the stimulus, or the rest of the sweep at 0."""
    protocol = build_current_protocol(protocol_type, FS)
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    assert protocol.step_levels == (None,)
    filled = build_current_protocol(protocol_type, FS, stimulus_duration=0.0)
    assert filled.stimulus_window_ms == (PRE, PRE + 0.0 + POST)


@pytest.mark.parametrize("builder", [build_current_protocol, build_voltage_protocol])
def test_pulse_train_window_runs_to_end(builder: Any) -> None:
    """A Pulse Train's window runs to the end of the sweep, where its pulses do."""
    protocol = builder(PULSE_TRAIN_PROTOCOL, FS)
    assert protocol.stimulus_window_ms == (PRE, TOTAL)
    assert protocol.step_levels == (None,)


def test_inactivation_windows_and_levels() -> None:
    """Inactivation reports the prepulse and test windows and the prepulse voltages."""
    protocol = build_voltage_protocol(
        INACTIVATION_PROTOCOL, FS, test_pulse_voltage=-10.0, **_INACTIVATION_RANGE
    )
    assert isinstance(protocol, InactivationProtocol)
    assert protocol.prepulse_window_ms == (0.0, PRE)
    assert protocol.test_window_ms == (PRE, PRE + STIM)
    assert protocol.stimulus_window_ms == protocol.test_window_ms
    assert protocol.step_levels == pytest.approx((-100.0, -80.0, -60.0, -40.0))
    np.testing.assert_array_equal(protocol.stimulus[:, 0], protocol.step_levels)


def test_inactivation_needs_a_prepulse_range() -> None:
    """An Inactivation protocol with a single prepulse voltage is rejected."""
    with pytest.raises(ValueError, match="prepulse range"):
        InactivationProtocol(
            **_common(),
            test_pulse_voltage=0.0,
            min_stimulus=-80.0,
            max_stimulus=-80.0,
            stimulus_step=10.0,
        )


def test_step_record_rejects_an_invalid_range() -> None:
    """A Step record checks its range when it is built directly."""
    with pytest.raises(ValueError, match="min_stimulus"):
        CurrentStepProtocol(
            **_common(), min_stimulus=5.0, max_stimulus=1.0, stimulus_step=1.0
        )


def test_record_is_frozen_and_stimulus_read_only() -> None:
    """Neither the parameters nor the stimulus of a record can change."""
    protocol = build_current_protocol(RAMP_PROTOCOL, FS)
    assert isinstance(protocol, CurrentRampProtocol)
    with pytest.raises(dataclasses.FrozenInstanceError):
        protocol.end_current = 1.0  # ty: ignore[invalid-assignment]
    with pytest.raises(ValueError, match="read-only"):
        protocol.stimulus[0, 0] = 1.0


def test_base_class_cannot_be_built() -> None:
    """ClampProtocol is only the shared base of the protocol records."""
    with pytest.raises(TypeError):
        ClampProtocol(**_common())  # ty: ignore[abstract-class-instantiation]


def test_time_axis_matches_samples() -> None:
    """The time axis has one entry per sample and spans the whole sweep."""
    protocol = build_current_protocol(STEP_PROTOCOL, FS)
    assert protocol.duration_ms == pytest.approx(TOTAL)
    assert protocol.time_ms.shape == (protocol.stimulus.shape[1],)
    assert protocol.time_ms[-1] == pytest.approx(TOTAL)


def test_time_axis_follows_sampling_interval_off_grid() -> None:
    """The time axis steps by the sampling interval when the duration is off-grid."""
    protocol = build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=7.3,
        stimulus_duration=11.1,
        post_stimulus_duration=3.3,
    )
    np.testing.assert_allclose(np.diff(protocol.time_ms), 0.025)


def test_noise_without_seed_records_a_reproducible_seed() -> None:
    """A Noise protocol without a seed records one that rebuilds the same noise."""
    protocol = build_current_protocol(NOISE_PROTOCOL, FS)
    assert isinstance(protocol, NoiseProtocol)
    assert isinstance(protocol.seed, int)
    rebuilt = build_current_protocol(NOISE_PROTOCOL, FS, seed=protocol.seed)
    np.testing.assert_array_equal(protocol.stimulus, rebuilt.stimulus)


def test_stimulus_is_built_once() -> None:
    """The stimulus is built on first access and the same array is returned after."""
    protocol = build_current_protocol(RAMP_PROTOCOL, FS)
    assert protocol.stimulus is protocol.stimulus


_RAMP = {"start_current": 0.0, "end_current": 1.0}
_STEP = {"min_stimulus": 1.0, "max_stimulus": 1.0, "stimulus_step": 0.0}
_PULSES = {"pulse_amplitude": 1.0}
_VOLTAGE_RAMP = {"holding_voltage": -70.0, "start_voltage": -80.0, "end_voltage": 40.0}
_VOLTAGE_PULSES = {"holding_voltage": -70.0, "pulse_amplitude": 0.0}


@pytest.mark.parametrize(
    ("record", "fields", "match"),
    [
        (CurrentRampProtocol, {**_common(sampling_frequency=0.0), **_RAMP}, "sampling"),
        (
            CurrentStepProtocol,
            {**_common(sampling_frequency=-1.0), **_STEP},
            "sampling",
        ),
        (
            VoltageStepProtocol,
            {
                **_common(
                    pre_stimulus_duration=0.0,
                    stimulus_duration=0.0,
                    post_stimulus_duration=0.0,
                ),
                **_STEP,
                "holding_voltage": -70.0,
            },
            "sweep duration",
        ),
        (
            VoltageRampProtocol,
            {**_common(stimulus_duration=0.0), **_VOLTAGE_RAMP},
            "ramp",
        ),
        (
            VoltagePulseTrainProtocol,
            {**_common(), **_VOLTAGE_PULSES, "pulse_width": 2.0, "pulse_interval": 2.0},
            "pulse_width",
        ),
        (
            VoltagePulseTrainProtocol,
            {**_common(), **_VOLTAGE_PULSES, "pulse_width": 3.0, "pulse_interval": 2.0},
            "pulse_width",
        ),
        (
            CurrentRampProtocol,
            {
                **_common(
                    pre_stimulus_duration=0.0,
                    stimulus_duration=0.0,
                    post_stimulus_duration=0.0,
                ),
                **_RAMP,
            },
            "sweep duration",
        ),
        (CurrentRampProtocol, {**_common(stimulus_duration=0.0), **_RAMP}, "ramp"),
        (
            CurrentPulseTrainProtocol,
            {
                **_common(),
                "pulse_amplitude": 1.0,
                "pulse_width": 5.0,
                "pulse_interval": 5.0,
            },
            "pulse_width",
        ),
        (
            NoiseProtocol,
            {**_common(), "mean_current": 0.0, "std_current": -1.0, "seed": 1},
            "std_current",
        ),
        (
            CurrentPulseTrainProtocol,
            {**_common(), **_PULSES, "pulse_width": -1.0, "pulse_interval": 0.0},
            "pulse_width must be positive",
        ),
        (
            CurrentPulseTrainProtocol,
            {**_common(), **_PULSES, "pulse_width": -3.0, "pulse_interval": -2.0},
            "pulse_width must be positive",
        ),
        (
            CurrentStepProtocol,
            {**_common(pre_stimulus_duration=-5.0), **_STEP},
            "pre_stimulus_duration must be >= 0",
        ),
        (
            CurrentStepProtocol,
            {**_common(post_stimulus_duration=-5.0), **_STEP},
            "post_stimulus_duration must be >= 0",
        ),
        (
            CurrentStepProtocol,
            {**_common(post_stimulus_duration=math.nan), **_STEP},
            "post_stimulus_duration must be finite",
        ),
        (
            SinusoidalProtocol,
            {**_common(), "dc_offset": 0.0, "amplitude": math.nan, "frequency": 10.0},
            "amplitude must be finite",
        ),
        (
            CurrentStepProtocol,
            {**_common(), **_STEP, "max_stimulus": math.inf},
            "max_stimulus must be finite",
        ),
    ],
)
def test_invalid_parameters_are_rejected_at_creation(
    record: Any, fields: dict[str, Any], match: str
) -> None:
    """Parameters that cannot give a stimulus are rejected when the record is made."""
    with pytest.raises(ValueError, match=match):
        record(**fields)
