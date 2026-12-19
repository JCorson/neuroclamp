"""Tests that protocol records sample their stimulus on the simulator's grid.

Durations that are not a whole number of sampling intervals are rounded to the
nearest sample, and the stimulus changes level exactly at the samples the
record's windows name.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from neuroclamp import (
    PROTOCOL_PRESETS,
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
    build_protocol_from_preset,
)
from neuroclamp.constants import SIM_SAMPLING_FREQ

FS = SIM_SAMPLING_FREQ  # 40 kHz: a sampling interval of 0.025 ms

# (pre, stimulus, post) durations in ms. 2.31, 1.01, 0.52 and 0.01 ms are not
# whole numbers of samples, and 0.0125 ms is exactly half a sample. The others
# are whole numbers of samples whose quotient by the 0.025 ms interval is not an
# integer in floating point: 0.3 ms is 12 samples but 0.3 / 0.025 is
# 11.999999999999998.
_OFF_GRID_TIMINGS = [
    (7.3, 11.1, 3.3),
    (2.31, 1.1, 1.3),
    (0.3, 0.3, 0.3),
    (0.0125, 0.3, 0.1),
    (1.01, 0.01, 0.52),
]

_INACTIVATION_LEVELS = (-100.0, -80.0, -60.0)

Factory = Callable[[dict[str, float]], ClampProtocol]


def _timing(pre: float, stimulus: float, post: float) -> dict[str, float]:
    """Return the timing fields of a protocol record at 40 kHz.

    Args:
        pre: Pre-stimulus duration in ms.
        stimulus: Stimulus duration in ms.
        post: Post-stimulus duration in ms.

    Returns:
        Keyword arguments for a protocol record.
    """
    return {
        "sampling_frequency": FS,
        "pre_stimulus_duration": pre,
        "stimulus_duration": stimulus,
        "post_stimulus_duration": post,
    }


def _single(level: float) -> dict[str, float]:
    """Return the level fields of a single-sweep stepped protocol.

    Args:
        level: The step level.

    Returns:
        Keyword arguments for a stepped protocol record.
    """
    return {"min_stimulus": level, "max_stimulus": level, "stimulus_step": 0.0}


# Each case builds a protocol and gives the stimulus outside the window, one
# value per sweep. Every waveform differs from that value at every sample of
# its window.
_LEVEL_CASES: dict[str, tuple[Factory, tuple[float, ...]]] = {
    "current step": (
        lambda t: CurrentStepProtocol(**t, **_single(5.0)),
        (0.0,),
    ),
    "voltage step": (
        lambda t: VoltageStepProtocol(**t, **_single(0.0), holding_voltage=-70.0),
        (-70.0,),
    ),
    "inactivation": (
        lambda t: InactivationProtocol(
            **t,
            min_stimulus=_INACTIVATION_LEVELS[0],
            max_stimulus=_INACTIVATION_LEVELS[-1],
            stimulus_step=20.0,
            test_pulse_voltage=-10.0,
        ),
        _INACTIVATION_LEVELS,
    ),
    "sinusoidal": (
        lambda t: SinusoidalProtocol(**t, dc_offset=1.0, amplitude=0.5, frequency=50.0),
        (0.0,),
    ),
    "chirp": (
        lambda t: ChirpProtocol(
            **t,
            dc_offset=1.0,
            amplitude=0.5,
            start_frequency=10.0,
            end_frequency=100.0,
        ),
        (0.0,),
    ),
    "noise": (
        lambda t: NoiseProtocol(**t, mean_current=5.0, std_current=0.0, seed=1),
        (0.0,),
    ),
}


def _window_samples(protocol: ClampProtocol) -> np.ndarray:
    """Return a mask of the samples within the protocol's stimulus window.

    Args:
        protocol: The protocol.

    Returns:
        Boolean mask over ``protocol.time_ms``.
    """
    start, end = protocol.stimulus_window_ms
    return (protocol.time_ms >= start) & (protocol.time_ms <= end)


@pytest.mark.parametrize("timing", _OFF_GRID_TIMINGS)
@pytest.mark.parametrize("case", list(_LEVEL_CASES))
def test_stimulus_changes_level_at_the_window_samples(
    case: str, timing: tuple[float, float, float]
) -> None:
    """The stimulus is off outside its window and on at every window sample."""
    factory, outside = _LEVEL_CASES[case]
    protocol = factory(_timing(*timing))
    start, end = protocol.stimulus_window_ms
    assert start in protocol.time_ms
    assert end in protocol.time_ms
    inside = _window_samples(protocol)
    baseline = np.array(outside)[:, np.newaxis]
    assert np.all(protocol.stimulus[:, ~inside] == baseline)
    assert np.all(protocol.stimulus[:, inside] != baseline)


@pytest.mark.parametrize("timing", [(2.31, 0.0, 1.3), (0.3, 0.0, 0.3)])
@pytest.mark.parametrize("case", ["sinusoidal", "chirp", "noise"])
def test_filling_waveform_runs_to_the_last_sample(
    case: str, timing: tuple[float, float, float]
) -> None:
    """A waveform with no stimulus duration runs from its start to the last sample."""
    factory, _ = _LEVEL_CASES[case]
    protocol = factory(_timing(*timing))
    start, end = protocol.stimulus_window_ms
    assert start in protocol.time_ms
    assert end == protocol.duration_ms
    inside = _window_samples(protocol)
    assert np.all(protocol.stimulus[:, ~inside] == 0.0)
    assert np.all(protocol.stimulus[:, inside] != 0.0)


def test_chirp_reaches_its_end_frequency_at_the_last_window_sample() -> None:
    """An off-grid chirp ends on the phase scipy gives at its full duration."""
    protocol = ChirpProtocol(
        **_timing(2.31, 11.1, 1.3),
        dc_offset=0.0,
        amplitude=1.0,
        start_frequency=10.0,
        end_frequency=100.0,
    )
    start, end = protocol.stimulus_window_ms
    duration_s = (end - start) / 1000.0
    # A linear chirp's phase at t1 is 2π(f0 + f1)·t1/2; the -90° shifts to sine.
    phase = 2 * np.pi * (10.0 + 100.0) * duration_s / 2
    last = protocol.stimulus[0, _window_samples(protocol)][-1]
    assert last == pytest.approx(np.sin(phase), abs=1e-9)


_RAMP_CASES: dict[str, tuple[Factory, float, float, float]] = {
    "current ramp": (
        lambda t: CurrentRampProtocol(**t, start_current=-2.0, end_current=3.0),
        -2.0,
        3.0,
        -2.0,
    ),
    "voltage ramp": (
        lambda t: VoltageRampProtocol(
            **t, holding_voltage=-70.0, start_voltage=-90.0, end_voltage=30.0
        ),
        -90.0,
        30.0,
        -70.0,
    ),
}


@pytest.mark.parametrize("timing", [t for t in _OFF_GRID_TIMINGS if t[1] > 0.1])
@pytest.mark.parametrize("case", list(_RAMP_CASES))
def test_ramp_runs_between_its_end_values_at_the_window_samples(
    case: str, timing: tuple[float, float, float]
) -> None:
    """A ramp has its start value at its first sample and its end value at its last."""
    factory, start_value, end_value, baseline = _RAMP_CASES[case]
    protocol = factory(_timing(*timing))
    inside = _window_samples(protocol)
    ramp = protocol.stimulus[0, inside]
    assert ramp[0] == start_value
    assert ramp[-1] == pytest.approx(end_value)
    assert np.all(np.diff(ramp) > 0)
    assert np.all(protocol.stimulus[0, ~inside] == baseline)


@pytest.mark.parametrize(
    "factory",
    [
        lambda t: CurrentPulseTrainProtocol(
            **t, pulse_amplitude=2.0, pulse_width=0.11, pulse_interval=0.31
        ),
        lambda t: VoltagePulseTrainProtocol(
            **t,
            holding_voltage=0.0,
            pulse_amplitude=2.0,
            pulse_width=0.11,
            pulse_interval=0.31,
        ),
    ],
    ids=["current", "voltage"],
)
def test_each_pulse_starts_at_the_sample_nearest_its_onset(factory: Factory) -> None:
    """Pulse onsets are rounded one by one, so rounding does not drift along a train."""
    protocol = factory(_timing(0.07, 5.0, 0.0))
    stimulus = protocol.stimulus[0]
    start, end = protocol.stimulus_window_ms
    assert start in protocol.time_ms
    assert end == protocol.duration_ms
    assert np.all(stimulus[protocol.time_ms < start] == 0.0)
    # The 17th pulse starts at 5.03 ms, before the sweep ends at 5.07 ms.
    onsets = [round((0.07 + k * 0.31) * FS / 1000.0) for k in range(17)]
    for onset in onsets:
        assert stimulus[onset] == 2.0
        assert stimulus[onset - 1] == 0.0
    assert np.count_nonzero(np.diff(stimulus) > 0) == len(onsets)


@pytest.mark.parametrize("timing", _OFF_GRID_TIMINGS)
def test_prepulse_ends_at_the_first_test_pulse_sample(
    timing: tuple[float, float, float],
) -> None:
    """The prepulse window ends on the sample where the test pulse begins."""
    factory, _ = _LEVEL_CASES["inactivation"]
    protocol = factory(_timing(*timing))
    assert isinstance(protocol, InactivationProtocol)
    prepulse_end = protocol.prepulse_window_ms[1]
    assert prepulse_end == protocol.test_window_ms[0]
    assert prepulse_end in protocol.time_ms


def test_whole_sample_duration_keeps_every_sample() -> None:
    """A 0.3 ms sweep at 40 kHz has all 13 samples despite float rounding."""
    protocol = CurrentStepProtocol(**_timing(0.0, 0.3, 0.0), **_single(1.0))
    assert protocol.stimulus.shape == (1, 13)
    assert protocol.time_ms.shape == (13,)
    assert protocol.duration_ms == pytest.approx(0.3)


def test_off_grid_sweep_is_rounded_to_the_nearest_sample() -> None:
    """A 2.31 ms sweep at 40 kHz (92.4 intervals) has 93 samples 0.025 ms apart."""
    protocol = CurrentStepProtocol(**_timing(1.0, 1.0, 0.31), **_single(1.0))
    assert protocol.stimulus.shape == (1, 93)
    np.testing.assert_allclose(np.diff(protocol.time_ms), 0.025)
    assert protocol.time_ms[0] == 0.0


def test_time_axis_is_whole_multiples_of_the_sampling_interval() -> None:
    """Every sample time is its index times the sampling interval, exactly."""
    protocol = CurrentStepProtocol(**_timing(7.3, 11.1, 3.3), **_single(1.0))
    index = np.arange(protocol.time_ms.size)
    np.testing.assert_array_equal(protocol.time_ms, index * (1000.0 / FS))


_CHIRP = {
    "dc_offset": 0.0,
    "amplitude": 1.0,
    "start_frequency": 10.0,
    "end_frequency": 100.0,
}


@pytest.mark.parametrize(
    ("record", "fields", "match"),
    [
        (
            CurrentStepProtocol,
            {**_timing(0.01, 0.0, 0.0), **_single(1.0)},
            "sampling interval",
        ),
        (
            CurrentRampProtocol,
            {**_timing(10.0, 0.01, 10.0), "start_current": 0.0, "end_current": 1.0},
            "sampling interval",
        ),
        (
            VoltageRampProtocol,
            {
                **_timing(0.0125, 0.0, 10.0),
                "holding_voltage": -70.0,
                "start_voltage": -80.0,
                "end_voltage": 40.0,
            },
            "sampling interval",
        ),
        (ChirpProtocol, {**_timing(10.0, 0.01, 10.0), **_CHIRP}, "sampling interval"),
        (ChirpProtocol, {**_timing(10.0, 0.0, 0.01), **_CHIRP}, "sampling interval"),
    ],
)
def test_waveforms_shorter_than_a_sample_are_rejected(
    record: Any, fields: dict[str, Any], match: str
) -> None:
    """A sweep or a ramp that rounds to no sampling interval cannot be built."""
    with pytest.raises(ValueError, match=match):
        record(**fields)


@pytest.mark.parametrize("preset", list(PROTOCOL_PRESETS))
def test_preset_windows_are_their_nominal_times(preset: str) -> None:
    """Preset durations are whole samples, so rounding leaves their windows as given."""
    protocol = build_protocol_from_preset(preset)
    pre = protocol.pre_stimulus_duration
    sweep = pre + protocol.stimulus_duration + protocol.post_stimulus_duration
    start, end = protocol.stimulus_window_ms
    assert start == pre
    assert end in (pre + protocol.stimulus_duration, sweep)
    assert protocol.stimulus.shape[1] == round(sweep * FS / 1000.0) + 1


@pytest.mark.parametrize("pre", [0.0375, 0.0625, 0.1125])
def test_window_length_does_not_depend_on_its_start(pre: float) -> None:
    """A one-interval ramp starting half-way between samples spans two samples."""
    protocol = CurrentRampProtocol(
        **_timing(pre, 0.025, 1.0), start_current=0.0, end_current=1.0
    )
    start, end = protocol.stimulus_window_ms
    assert end - start == pytest.approx(0.025)
    assert np.count_nonzero(_window_samples(protocol)) == 2
