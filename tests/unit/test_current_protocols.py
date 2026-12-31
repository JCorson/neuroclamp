"""Tests for the waveforms of the current clamp protocol records.

Each test builds a record and checks the shape of its single sweep. The
records' parameter checks are tested in ``test_clamp_protocol.py``.
"""

from functools import partial

import numpy as np
import pytest

from neuroclamp import (
    ChirpProtocol,
    CurrentPulseTrainProtocol,
    CurrentRampProtocol,
    CurrentStepProtocol,
    NoiseProtocol,
    SinusoidalProtocol,
)
from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    NOISE_PROTOCOL,
    SIM_SAMPLING_FREQ,
    SINUSOIDAL_PROTOCOL,
)
from tests._stimuli import expected_length, timing

FS = 10_000.0  # Hz (10 kHz for faster testing)

# Timing fields at FS unless a test passes its own sampling frequency.
_timing = partial(timing, sampling_frequency=FS)


def _step(amplitude: float, **window: float) -> np.ndarray:
    """Return the sweep of a single-level current step.

    Args:
        amplitude: Step amplitude in µA/cm².
        **window: Arguments for ``_timing``.

    Returns:
        Current in µA/cm².
    """
    return CurrentStepProtocol(
        **_timing(**window),
        min_stimulus=amplitude,
        max_stimulus=amplitude,
        stimulus_step=0.0,
    ).stimulus[0]


# =============================================================================
# Step
# =============================================================================


def test_step_filling_the_sweep() -> None:
    """A step with no pre- or post-stimulus period is the amplitude throughout."""
    current = _step(5.0, stimulus_ms=10.0)

    assert np.allclose(current, 5.0)
    assert len(current) == expected_length(10.0, FS)


def test_step_with_delay() -> None:
    """A step is 0 before and after the stimulus and the amplitude during it."""
    protocol = CurrentStepProtocol(
        **_timing(pre_ms=2.0, stimulus_ms=5.0, post_ms=3.0),
        min_stimulus=3.0,
        max_stimulus=3.0,
        stimulus_step=0.0,
    )
    current = protocol.stimulus[0]
    t = protocol.time_ms

    assert np.allclose(current[t < 2.0], 0.0)
    assert np.allclose(current[(t >= 2.0) & (t <= 7.0)], 3.0)
    assert np.allclose(current[t > 7.0], 0.0)


def test_steps_are_added_to_the_holding_current() -> None:
    """The hold runs throughout each sweep, and the levels leave it out."""
    protocol = CurrentStepProtocol(
        **_timing(pre_ms=2.0, stimulus_ms=5.0, post_ms=3.0),
        min_stimulus=-4.0,
        max_stimulus=0.0,
        stimulus_step=4.0,
        holding_current=-2.0,
    )
    t = protocol.time_ms
    during = (t >= 2.0) & (t <= 7.0)

    assert np.allclose(protocol.stimulus[:, ~during], -2.0)
    assert np.allclose(protocol.stimulus[0, during], -6.0)
    assert np.allclose(protocol.stimulus[1, during], -2.0)
    assert protocol.step_levels == pytest.approx((-4.0, 0.0))


def test_step_stays_between_zero_and_amplitude() -> None:
    """A step never leaves the range from 0 to its amplitude."""
    current = _step(10.0, pre_ms=5.0, stimulus_ms=10.0, post_ms=5.0)

    assert np.min(current) >= -1e-10
    assert np.max(current) <= 10.0 + 1e-10


# =============================================================================
# Ramp
# =============================================================================


def _ramp(start: float, end: float, **window: float) -> CurrentRampProtocol:
    """Return a current ramp record.

    Args:
        start: Current at the start of the ramp in µA/cm².
        end: Current at the end of the ramp in µA/cm².
        **window: Arguments for ``_timing``.

    Returns:
        The ramp protocol.
    """
    return CurrentRampProtocol(
        **_timing(**window), start_current=start, end_current=end
    )


def test_ramp_filling_the_sweep() -> None:
    """A ramp over the whole sweep runs from its start to its end current."""
    current = _ramp(0.0, 5.0, stimulus_ms=10.0).stimulus[0]

    assert np.isclose(current[0], 0.0, atol=1e-10)
    assert np.isclose(current[-1], 5.0, atol=1e-10)
    assert len(current) == expected_length(10.0, FS)


def test_ramp_with_delay() -> None:
    """A delayed ramp holds its start current outside the ramp and rises in it."""
    protocol = _ramp(1.0, 6.0, pre_ms=5.0, stimulus_ms=10.0, post_ms=5.0)
    current = protocol.stimulus[0]
    t = protocol.time_ms

    assert np.allclose(current[t < 5.0], 1.0)
    ramp_currents = current[(t >= 5.0) & (t <= 15.0)]
    assert np.all(np.diff(ramp_currents) >= -1e-10)
    assert np.allclose(current[t > 15.0], 1.0)


def test_ramp_is_linear() -> None:
    """A ramp has the slope and intercept of its start and end currents."""
    current = _ramp(-2.0, 8.0, stimulus_ms=10.0).stimulus[0]

    time_array = np.linspace(0, 10.0, len(current))
    slope, intercept = np.polyfit(time_array, current, 1)

    assert np.isclose(slope, (8.0 - -2.0) / 10.0, rtol=1e-6)
    assert np.isclose(intercept, -2.0, atol=1e-6)


def test_ramp_decreasing() -> None:
    """A ramp from a higher to a lower current falls monotonically."""
    protocol = _ramp(6.0, 1.0, pre_ms=5.0, stimulus_ms=10.0, post_ms=5.0)
    t = protocol.time_ms

    ramp_currents = protocol.stimulus[0][(t >= 5.0) & (t <= 15.0)]
    assert np.all(np.diff(ramp_currents) <= 1e-10)


# =============================================================================
# Pulse train
# =============================================================================


def _pulse_train(
    width: float, interval: float, amplitude: float, **window: float
) -> CurrentPulseTrainProtocol:
    """Return a current pulse train record.

    Args:
        width: Pulse width in ms.
        interval: Interval between pulse starts in ms.
        amplitude: Pulse amplitude in µA/cm².
        **window: Arguments for ``_timing``.

    Returns:
        The pulse train protocol.
    """
    return CurrentPulseTrainProtocol(
        **_timing(**window),
        pulse_amplitude=amplitude,
        pulse_width=width,
        pulse_interval=interval,
    )


def test_pulse_train_values() -> None:
    """A pulse train is either 0 or the pulse amplitude."""
    current = _pulse_train(2.0, 5.0, 4.0, stimulus_ms=20.0).stimulus[0]

    assert len(current) == expected_length(20.0, FS)
    for value in np.unique(current):
        assert np.isclose(value, 0.0, atol=1e-10) or np.isclose(value, 4.0)


def test_pulse_timing() -> None:
    """Pulses start at the train start and repeat at the pulse interval."""
    protocol = _pulse_train(1.0, 4.0, 3.0, pre_ms=2.0, stimulus_ms=13.0)
    current = protocol.stimulus[0]
    t = protocol.time_ms

    for pulse_start in (2.0, 6.0, 10.0, 14.0):
        pulse_mask = (t >= pulse_start) & (t <= pulse_start + 1.0)
        assert np.any(pulse_mask)
        assert np.allclose(current[pulse_mask], 3.0)


def test_pulse_train_runs_to_the_end_of_the_sweep() -> None:
    """Pulses continue from the train start until the sweep ends."""
    pre, sweep, width, interval = 1.0, 20.0, 1.0, 3.0
    protocol = _pulse_train(width, interval, 2.0, pre_ms=pre, stimulus_ms=sweep - pre)
    current = protocol.stimulus[0]
    t = protocol.time_ms

    n_pulses = int((sweep - pre) / interval) + 1
    onsets = [pre + k * interval for k in range(n_pulses)]
    for onset in onsets:
        assert current[np.argmin(np.abs(t - (onset + width / 2)))] == 2.0
        assert current[np.argmin(np.abs(t - (onset - width / 2)))] == 0.0
    rising_edges = np.sum(np.diff(current) > 0)
    assert rising_edges == n_pulses


# =============================================================================
# Sinusoidal
# =============================================================================


def _sine(
    dc_offset: float, amplitude: float, frequency: float, **window: float
) -> np.ndarray:
    """Return the sweep of a sinusoidal current.

    Args:
        dc_offset: DC offset in µA/cm².
        amplitude: Sine amplitude in µA/cm².
        frequency: Sine frequency in Hz.
        **window: Arguments for ``_timing``.

    Returns:
        Current in µA/cm².
    """
    return SinusoidalProtocol(
        **_timing(**window),
        dc_offset=dc_offset,
        amplitude=amplitude,
        frequency=frequency,
    ).stimulus[0]


def test_sinusoid_offset_and_amplitude() -> None:
    """A sinusoid oscillates about its DC offset with twice its amplitude as range."""
    current = _sine(2.0, 1.0, 100.0, stimulus_ms=10.0)

    assert len(current) == expected_length(10.0, FS)
    assert np.isclose(np.mean(current), 2.0, atol=0.1)
    assert np.isclose(np.max(current) - np.min(current), 2.0, rtol=0.1)


def test_sinusoid_frequency() -> None:
    """A sinusoid crosses its offset twice per period."""
    duration, frequency = 100.0, 50.0
    current = _sine(
        0.0, 1.0, frequency, stimulus_ms=duration, sampling_frequency=5000.0
    )

    assert np.abs(np.mean(current)) < 0.01
    zero_crossings = np.sum(np.diff(np.sign(current)) != 0)
    expected_crossings = 2 * frequency * (duration / 1000.0)
    assert np.abs(zero_crossings - expected_crossings) < 4


def test_sinusoid_starts_at_its_offset() -> None:
    """A sinusoid starts in sine phase, at its DC offset."""
    current = _sine(1.0, 1.0, 100.0, stimulus_ms=10.0)

    assert current[0] == pytest.approx(1.0, abs=1e-10)


# =============================================================================
# Chirp
# =============================================================================


def _chirp(
    dc_offset: float,
    amplitude: float,
    start_frequency: float,
    end_frequency: float,
    **window: float,
) -> np.ndarray:
    """Return the sweep of a chirp current.

    Args:
        dc_offset: DC offset in µA/cm².
        amplitude: Chirp amplitude in µA/cm².
        start_frequency: Frequency at the start of the sweep in Hz.
        end_frequency: Frequency at the end of the sweep in Hz.
        **window: Arguments for ``_timing``.

    Returns:
        Current in µA/cm².
    """
    return ChirpProtocol(
        **_timing(**window),
        dc_offset=dc_offset,
        amplitude=amplitude,
        start_frequency=start_frequency,
        end_frequency=end_frequency,
    ).stimulus[0]


def test_chirp_offset_and_bounds() -> None:
    """A chirp oscillates about its DC offset within its amplitude."""
    current = _chirp(1.0, 0.5, 10.0, 100.0, stimulus_ms=20.0)

    assert len(current) == expected_length(20.0, FS)
    assert np.isclose(np.mean(current), 1.0, atol=0.1)
    assert np.max(current) <= 1.5 + 1e-10
    assert np.min(current) >= 0.5 - 1e-10


def test_chirp_frequency_progression() -> None:
    """A rising chirp crosses zero more often in its second half."""
    current = _chirp(0.0, 1.0, 5.0, 50.0, stimulus_ms=50.0, sampling_frequency=2000.0)

    first_half = current[: len(current) // 2]
    second_half = current[len(current) // 2 :]
    first_crossings = np.sum(np.diff(np.sign(first_half)) != 0)
    second_crossings = np.sum(np.diff(np.sign(second_half)) != 0)

    assert second_crossings > first_crossings


def test_chirp_sine_phase() -> None:
    """A chirp uses sine phase: its value at stimulus onset is the DC offset.

    scipy.signal.chirp defaults to cosine phase; phi=-90 shifts it to sine.
    sin(0) = 0, so the first sample of the stimulus window equals the offset.
    """
    current = _chirp(2.0, 1.5, 5.0, 50.0, pre_ms=10.0, stimulus_ms=30.0, post_ms=10.0)

    # pre_stimulus_duration=10 ms → index = 10 ms / (1000/10000 ms) = 100
    stim_start_index = int(10.0 / (1000.0 / FS))
    assert current[stim_start_index] == pytest.approx(2.0, abs=1e-10)


# =============================================================================
# Noise
# =============================================================================


def _noise(mean: float, std: float, seed: int, **window: float) -> np.ndarray:
    """Return the sweep of a Gaussian noise current.

    Args:
        mean: Mean current in µA/cm².
        std: Standard deviation in µA/cm².
        seed: Seed of the random generator.
        **window: Arguments for ``_timing``.

    Returns:
        Current in µA/cm².
    """
    return NoiseProtocol(
        **_timing(**window), mean_current=mean, std_current=std, seed=seed
    ).stimulus[0]


def test_noise_statistics() -> None:
    """Noise has the requested mean and standard deviation."""
    # 100 kHz gives ~1001 samples for reliable stats
    current = _noise(2.0, 0.5, 42, stimulus_ms=10.0, sampling_frequency=100_000.0)

    assert len(current) == expected_length(10.0, 100_000.0)
    assert np.isclose(np.mean(current), 2.0, atol=0.1)
    assert np.isclose(np.std(current), 0.5, atol=0.1)


def test_noise_reproducibility() -> None:
    """The same seed gives the same noise."""
    window = {"stimulus_ms": 5.0, "sampling_frequency": SIM_SAMPLING_FREQ}

    np.testing.assert_array_equal(
        _noise(1.0, 0.2, 123, **window), _noise(1.0, 0.2, 123, **window)
    )


def test_noise_different_seeds() -> None:
    """Different seeds give different noise."""
    window = {"stimulus_ms": 5.0, "sampling_frequency": SIM_SAMPLING_FREQ}

    assert not np.allclose(_noise(1.0, 0.2, 1, **window), _noise(1.0, 0.2, 2, **window))


def test_noise_distribution() -> None:
    """Noise is roughly Gaussian: ~68% within 1 std and ~95% within 2."""
    current = _noise(0.0, 1.0, 456, stimulus_ms=100.0, sampling_frequency=1000.0)

    assert np.sum(np.abs(current) <= 1.0) / len(current) > 0.6
    assert np.sum(np.abs(current) <= 2.0) / len(current) > 0.9


# =============================================================================
# Stimulus window of the sinusoidal, chirp and noise waveforms
# =============================================================================

_FILL_PRE, _FILL_SWEEP = 5.0, 20.0


def _filling(record: str, **window: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the sweep and time axis of a sinusoidal, chirp or noise record.

    Args:
        record: ``"Sinusoidal"``, ``"Chirp"`` or ``"Noise"``.
        **window: Arguments for ``_timing``.

    Returns:
        Tuple of (current in µA/cm², time in ms).
    """
    protocol = {
        SINUSOIDAL_PROTOCOL: lambda: SinusoidalProtocol(
            **_timing(**window), dc_offset=1.0, amplitude=2.0, frequency=200.0
        ),
        CHIRP_PROTOCOL: lambda: ChirpProtocol(
            **_timing(**window),
            dc_offset=1.0,
            amplitude=2.0,
            start_frequency=50.0,
            end_frequency=500.0,
        ),
        NOISE_PROTOCOL: lambda: NoiseProtocol(
            **_timing(**window), mean_current=1.0, std_current=2.0, seed=3
        ),
    }[record]()
    return protocol.stimulus[0], protocol.time_ms


@pytest.mark.parametrize(
    "record", [SINUSOIDAL_PROTOCOL, CHIRP_PROTOCOL, NOISE_PROTOCOL]
)
def test_zero_stimulus_duration_fills_the_rest_of_the_sweep(record: str) -> None:
    """With a stimulus duration of 0 the waveform runs from its onset to the end.

    The sine and the chirp follow their closed forms over the whole window; the
    chirp sweeps from its start to its end frequency over that window.

    Args:
        record: The protocol record under test.
    """
    current, t = _filling(
        record,
        pre_ms=_FILL_PRE,
        stimulus_ms=0.0,
        post_ms=_FILL_SWEEP - _FILL_PRE,
    )
    before, during = t < _FILL_PRE, t >= _FILL_PRE
    tau = (t[during] - _FILL_PRE) / 1000.0  # s from onset

    assert len(current) == expected_length(_FILL_SWEEP, FS)
    np.testing.assert_array_equal(current[before], 0.0)
    if record == SINUSOIDAL_PROTOCOL:
        expected = 1.0 + 2.0 * np.sin(2 * np.pi * 200.0 * tau)
        np.testing.assert_allclose(current[during], expected, atol=1e-9)
    elif record == CHIRP_PROTOCOL:
        sweep_s = (_FILL_SWEEP - _FILL_PRE) / 1000.0
        phase = 50.0 * tau + (500.0 - 50.0) * tau**2 / (2 * sweep_s)
        expected = 1.0 + 2.0 * np.sin(2 * np.pi * phase)
        np.testing.assert_allclose(current[during], expected, atol=1e-9)
    else:
        assert np.all(current[during] != 0.0)


@pytest.mark.parametrize(
    "record", [SINUSOIDAL_PROTOCOL, CHIRP_PROTOCOL, NOISE_PROTOCOL]
)
def test_waveform_stops_at_the_end_of_its_stimulus(record: str) -> None:
    """With a post-stimulus period the waveform is 0 after the stimulus ends.

    Args:
        record: The protocol record under test.
    """
    current, t = _filling(record, pre_ms=5.0, stimulus_ms=10.0, post_ms=5.0)

    np.testing.assert_array_equal(current[t < 5.0], 0.0)
    np.testing.assert_array_equal(current[t > 15.0], 0.0)
    assert np.any(current[(t >= 5.0) & (t <= 15.0)] != 0.0)


# =============================================================================
# All waveforms
# =============================================================================


def test_every_waveform_is_a_finite_sweep_of_the_right_length() -> None:
    """Every current waveform gives one finite sample per sampling interval."""
    duration = 5.0
    sweeps = [
        _step(1.0, stimulus_ms=duration),
        _ramp(0.0, 2.0, stimulus_ms=duration).stimulus[0],
        _pulse_train(1.0, 2.5, 1.0, stimulus_ms=duration).stimulus[0],
        _sine(1.0, 0.5, 50.0, stimulus_ms=duration),
        _chirp(1.0, 0.5, 10.0, 100.0, stimulus_ms=duration),
        _noise(1.0, 0.1, 42, stimulus_ms=duration),
    ]

    for current in sweeps:
        assert np.all(np.isfinite(current))
        assert len(current) == expected_length(duration, FS)


@pytest.mark.parametrize("sampling_frequency", [1000.0, 10_000.0, 100_000.0])
def test_sweep_length_follows_the_sampling_frequency(
    sampling_frequency: float,
) -> None:
    """A sweep has one sample per sampling interval at any sampling frequency.

    Args:
        sampling_frequency: Sampling frequency in Hz.
    """
    current = _step(1.0, stimulus_ms=5.0, sampling_frequency=sampling_frequency)

    assert len(current) == expected_length(5.0, sampling_frequency)


def test_edge_cases() -> None:
    """A very short sweep and a very small amplitude still give a step."""
    assert len(_step(1.0, stimulus_ms=0.1)) >= 1
    assert np.allclose(_step(1e-6, stimulus_ms=1.0), 1e-6)
