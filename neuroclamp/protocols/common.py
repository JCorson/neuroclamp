"""Waveform helpers shared by the current and voltage clamp protocol records.

The protocol records check every parameter when they are created, so these
helpers assume a positive sweep duration and sampling frequency, a ramp of
non-zero duration and pulses shorter than the pulse interval.
"""

import numpy as np


def _calculate_time_parameters(
    duration: float, sampling_frequency: float
) -> tuple[int, np.ndarray]:
    """Return the sample count and sample times of a sweep.

    Args:
        duration: Total duration in milliseconds
        sampling_frequency: Sampling frequency in Hz

    Returns:
        Tuple of (num_points, time_array)
    """
    time_step = 1.0 / sampling_frequency * 1000.0  # Convert Hz to milliseconds
    num_points = int(duration / time_step) + 1
    time_array = np.linspace(0, duration, num_points)
    return num_points, time_array


def _apply_time_window(
    time_array: np.ndarray,
    start_time: float,
    duration: float,
) -> np.ndarray:
    """Create a boolean mask for a time window.

    Args:
        time_array: Array of time points
        start_time: Start time of the window
        duration: Duration of the window

    Returns:
        Boolean mask array
    """
    end_time = start_time + duration
    return (time_array >= start_time) & (time_array <= end_time)


def _generate_step_protocol(
    duration: float,
    amplitude: float,
    baseline: float,
    step_start: float,
    step_duration: float,
    sampling_frequency: float,
) -> np.ndarray:
    """Generate a step waveform (current or voltage).

    Args:
        duration: Total duration of the protocol in milliseconds
        amplitude: Amplitude of the step
        baseline: Baseline value (0 for current, holding voltage for voltage)
        step_start: Time when the step begins in milliseconds
        step_duration: Duration of the step in milliseconds
        sampling_frequency: Sampling frequency in Hz

    Returns:
        Array of protocol values
    """
    num_points, time_array = _calculate_time_parameters(duration, sampling_frequency)

    # Initialize array with baseline
    protocol_array = np.full(num_points, baseline)

    # Set step values
    step_mask = _apply_time_window(time_array, step_start, step_duration)
    protocol_array[step_mask] = amplitude

    return protocol_array


def _generate_ramp_protocol(
    duration: float,
    start_value: float,
    end_value: float,
    baseline: float,
    ramp_start: float,
    ramp_duration: float,
    sampling_frequency: float,
) -> np.ndarray:
    """Generate a linear ramp waveform (current or voltage).

    Args:
        duration: Total duration of the protocol in milliseconds
        start_value: Starting value of the ramp
        end_value: Ending value of the ramp
        baseline: Baseline value (start_value for current, holding voltage for voltage)
        ramp_start: Time when the ramp begins in milliseconds
        ramp_duration: Duration of the ramp in milliseconds
        sampling_frequency: Sampling frequency in Hz

    Returns:
        Array of protocol values
    """
    num_points, time_array = _calculate_time_parameters(duration, sampling_frequency)

    # Initialize array with baseline
    protocol_array = np.full(num_points, baseline)

    # Set ramp values
    ramp_mask = _apply_time_window(time_array, ramp_start, ramp_duration)

    if np.any(ramp_mask):
        ramp_times = time_array[ramp_mask]
        # Linear interpolation for the ramp
        protocol_array[ramp_mask] = start_value + (end_value - start_value) * (
            (ramp_times - ramp_start) / ramp_duration
        )

    return protocol_array


def _generate_pulse_train_protocol(
    duration: float,
    pulse_amplitude: float,
    pulse_width: float,
    pulse_interval: float,
    baseline: float,
    train_start: float,
    sampling_frequency: float,
) -> np.ndarray:
    """Generate a pulse train waveform (current or voltage).

    Pulses repeat from ``train_start`` until the end of the sweep.

    Args:
        duration: Total duration of the protocol in milliseconds
        pulse_amplitude: Amplitude of each pulse
        pulse_width: Width of each pulse in milliseconds
        pulse_interval: Time between pulse onsets in milliseconds
        baseline: Baseline value (0 for current, holding voltage for voltage)
        train_start: Time when the pulse train begins in milliseconds
        sampling_frequency: Sampling frequency in Hz

    Returns:
        Array of protocol values
    """
    num_points, time_array = _calculate_time_parameters(duration, sampling_frequency)

    # Initialize array with baseline
    protocol_array = np.full(num_points, baseline)

    # Calculate maximum number of pulses that fit
    max_pulses = int((duration - train_start) / pulse_interval) + 1

    # Generate each pulse
    for pulse_idx in range(max_pulses):
        pulse_start_time = train_start + pulse_idx * pulse_interval

        # Check if pulse fits within duration
        if pulse_start_time >= duration:
            break

        # Set pulse values
        pulse_mask = _apply_time_window(time_array, pulse_start_time, pulse_width)
        protocol_array[pulse_mask] = pulse_amplitude

    return protocol_array


def _step_levels(
    min_stimulus: float, max_stimulus: float, stimulus_step: float
) -> np.ndarray:
    """Return the level of each sweep of a stepped protocol family.

    The family runs from ``min_stimulus`` to ``max_stimulus`` in increments of
    ``stimulus_step``; the number of levels is rounded so that a range that is
    not an exact multiple of the step still ends on ``max_stimulus``.

    Args:
        min_stimulus: First level (µA/cm² or mV).
        max_stimulus: Last level; equal to ``min_stimulus`` for a single sweep.
        stimulus_step: Spacing between levels; ignored for a single sweep.

    Returns:
        1-D array of levels, one per sweep.
    """
    if min_stimulus == max_stimulus:
        return np.array([min_stimulus], dtype=float)
    n_steps = round((max_stimulus - min_stimulus) / stimulus_step) + 1
    return np.linspace(min_stimulus, max_stimulus, n_steps)
