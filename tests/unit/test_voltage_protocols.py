"""Tests for the waveforms of the voltage clamp protocol records.

Each test builds a record and checks the shape of its single sweep. The
records' parameter checks are tested in ``test_clamp_protocol.py``.
"""

import numpy as np
import pytest

from neuroclamp import (
    VoltagePulseTrainProtocol,
    VoltageRampProtocol,
    VoltageStepProtocol,
)

FS = 10_000.0  # Hz


def _timing(
    stimulus_ms: float,
    pre_ms: float = 0.0,
    post_ms: float = 0.0,
    sampling_frequency: float = FS,
) -> dict[str, float]:
    """Return the timing fields of a protocol record.

    Args:
        stimulus_ms: Stimulus duration in ms.
        pre_ms: Pre-stimulus duration in ms.
        post_ms: Post-stimulus duration in ms.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Keyword arguments for a protocol record.
    """
    return {
        "sampling_frequency": sampling_frequency,
        "pre_stimulus_duration": pre_ms,
        "stimulus_duration": stimulus_ms,
        "post_stimulus_duration": post_ms,
    }


def _expected_length(duration: float, sampling_frequency: float = FS) -> int:
    """Return the number of samples in a sweep, both ends included.

    Args:
        duration: Sweep duration in ms.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Number of samples.
    """
    return int(duration / (1000.0 / sampling_frequency)) + 1


def _step(level: float, holding: float = -70.0, **timing: float) -> VoltageStepProtocol:
    """Return a single-level voltage step record.

    Args:
        level: Step voltage in mV.
        holding: Holding voltage in mV.
        **timing: Arguments for ``_timing``.

    Returns:
        The step protocol.
    """
    return VoltageStepProtocol(
        **_timing(**timing),
        holding_voltage=holding,
        min_stimulus=level,
        max_stimulus=level,
        stimulus_step=0.0,
    )


def _ramp(
    start: float, end: float, holding: float = -70.0, **timing: float
) -> VoltageRampProtocol:
    """Return a voltage ramp record.

    Args:
        start: Voltage at the start of the ramp in mV.
        end: Voltage at the end of the ramp in mV.
        holding: Holding voltage in mV.
        **timing: Arguments for ``_timing``.

    Returns:
        The ramp protocol.
    """
    return VoltageRampProtocol(
        **_timing(**timing),
        holding_voltage=holding,
        start_voltage=start,
        end_voltage=end,
    )


def _pulse_train(
    width: float,
    interval: float,
    amplitude: float,
    holding: float = -70.0,
    **timing: float,
) -> VoltagePulseTrainProtocol:
    """Return a voltage pulse train record.

    Args:
        width: Pulse width in ms.
        interval: Interval between pulse starts in ms.
        amplitude: Pulse voltage in mV.
        holding: Holding voltage between pulses in mV.
        **timing: Arguments for ``_timing``.

    Returns:
        The pulse train protocol.
    """
    return VoltagePulseTrainProtocol(
        **_timing(**timing),
        holding_voltage=holding,
        pulse_amplitude=amplitude,
        pulse_width=width,
        pulse_interval=interval,
    )


# =============================================================================
# Step
# =============================================================================


def test_step_filling_the_sweep() -> None:
    """A step with no pre- or post-stimulus period is the step voltage throughout."""
    voltage = _step(-30.0, stimulus_ms=10.0).stimulus[0]

    assert np.allclose(voltage, -30.0)
    assert len(voltage) == _expected_length(10.0)


def test_step_with_delay_and_holding() -> None:
    """A step holds before and after the stimulus and is the step voltage during it."""
    protocol = _step(0.0, holding=-80.0, pre_ms=2.0, stimulus_ms=5.0, post_ms=3.0)
    voltage = protocol.stimulus[0]
    t = protocol.time_ms

    assert np.allclose(voltage[t < 2.0], -80.0)
    assert np.allclose(voltage[(t >= 2.0) & (t <= 7.0)], 0.0)
    assert np.allclose(voltage[t > 7.0], -80.0)


# =============================================================================
# Ramp
# =============================================================================


def test_ramp_filling_the_sweep() -> None:
    """A ramp over the whole sweep runs from its start to its end voltage."""
    voltage = _ramp(-80.0, 40.0, stimulus_ms=10.0).stimulus[0]

    assert np.isclose(voltage[0], -80.0, atol=1e-10)
    assert np.isclose(voltage[-1], 40.0, atol=1e-10)
    assert len(voltage) == _expected_length(10.0)


def test_ramp_with_delay() -> None:
    """A delayed ramp holds outside the ramp and rises in it."""
    protocol = _ramp(-100.0, 60.0, pre_ms=5.0, stimulus_ms=10.0, post_ms=5.0)
    voltage = protocol.stimulus[0]
    t = protocol.time_ms

    assert np.allclose(voltage[t < 5.0], -70.0)
    ramp_voltages = voltage[(t >= 5.0) & (t <= 15.0)]
    assert np.all(np.diff(ramp_voltages) >= -1e-10)
    assert np.allclose(voltage[t > 15.0], -70.0)


def test_ramp_decreasing() -> None:
    """A ramp from a higher to a lower voltage falls monotonically."""
    protocol = _ramp(60.0, -100.0, pre_ms=5.0, stimulus_ms=10.0, post_ms=5.0)
    t = protocol.time_ms

    ramp_voltages = protocol.stimulus[0][(t >= 5.0) & (t <= 15.0)]
    assert np.all(np.diff(ramp_voltages) <= 1e-10)


# =============================================================================
# Pulse train
# =============================================================================


def test_pulse_train_values() -> None:
    """A pulse train is either the holding voltage or the pulse voltage."""
    voltage = _pulse_train(2.0, 5.0, 0.0, stimulus_ms=20.0).stimulus[0]

    assert len(voltage) == _expected_length(20.0)
    for value in np.unique(voltage):
        assert np.isclose(value, -70.0) or np.isclose(value, 0.0, atol=1e-10)


def test_pulse_timing() -> None:
    """Pulses start at the train start and repeat at the pulse interval."""
    protocol = _pulse_train(1.0, 4.0, 20.0, holding=-80.0, pre_ms=2.0, stimulus_ms=13.0)
    voltage = protocol.stimulus[0]
    t = protocol.time_ms

    for pulse_start in (2.0, 6.0, 10.0, 14.0):
        pulse_mask = (t >= pulse_start) & (t <= pulse_start + 1.0)
        assert np.any(pulse_mask)
        assert np.allclose(voltage[pulse_mask], 20.0)


def test_pulse_train_runs_to_the_end_of_the_sweep() -> None:
    """Pulses continue from the train start until the sweep ends."""
    pre, sweep, width, interval = 1.0, 20.0, 1.0, 3.0
    protocol = _pulse_train(
        width, interval, 0.0, holding=-80.0, pre_ms=pre, stimulus_ms=sweep - pre
    )
    voltage = protocol.stimulus[0]
    t = protocol.time_ms

    n_pulses = int((sweep - pre) / interval) + 1
    for onset in (pre + k * interval for k in range(n_pulses)):
        assert voltage[np.argmin(np.abs(t - (onset + width / 2)))] == 0.0
        assert voltage[np.argmin(np.abs(t - (onset - width / 2)))] == -80.0
    assert np.sum(np.diff(voltage) > 0) == n_pulses


# =============================================================================
# All waveforms
# =============================================================================


def test_every_waveform_is_a_finite_sweep_of_the_right_length() -> None:
    """Every voltage waveform gives one finite sample per sampling interval."""
    duration = 5.0
    protocols = [
        _step(-30.0, stimulus_ms=duration),
        _ramp(-80.0, 40.0, stimulus_ms=duration),
        _pulse_train(1.0, 3.0, 0.0, stimulus_ms=duration),
    ]

    for protocol in protocols:
        voltage = protocol.stimulus[0]
        assert np.all(np.isfinite(voltage))
        assert len(voltage) == _expected_length(duration)


@pytest.mark.parametrize("sampling_frequency", [1000.0, 10_000.0, 100_000.0])
def test_sweep_length_follows_the_sampling_frequency(
    sampling_frequency: float,
) -> None:
    """A sweep has one sample per sampling interval at any sampling frequency.

    Args:
        sampling_frequency: Sampling frequency in Hz.
    """
    protocol = _step(-20.0, stimulus_ms=3.0, sampling_frequency=sampling_frequency)

    assert len(protocol.stimulus[0]) == _expected_length(3.0, sampling_frequency)


def test_edge_cases() -> None:
    """A very short sweep and a very shallow ramp still give a finite command."""
    assert len(_step(-30.0, stimulus_ms=0.1).stimulus[0]) >= 1

    voltage = _ramp(-70.0, -70.0 + 1e-6, stimulus_ms=1.0).stimulus[0]
    assert np.all(np.isfinite(voltage))
    assert np.max(voltage) - np.min(voltage) >= 0
