"""Waveform helpers shared by the clamp protocol records.

Durations and window times are rounded to the nearest sample (see
:mod:`neuroclamp._sampling`), and the waveforms change level by sample index,
so a stimulus changes level exactly at the samples its window times name. A
window includes both of its end samples.

The protocol records check every parameter when they are created, so these
helpers assume a sweep of at least two samples, a positive sampling frequency,
a ramp that spans at least one sampling interval and pulses shorter than the
pulse interval.
"""

import numpy as np

from .._sampling import _nearest_sample


def _window_mask(
    n_samples: int, start_ms: float, end_ms: float, sampling_frequency: float
) -> np.ndarray:
    """Return a mask of the samples in a window, both end samples included.

    Args:
        n_samples: Number of samples in the sweep.
        start_ms: Start of the window in ms; rounded to the nearest sample.
        end_ms: End of the window in ms; rounded to the nearest sample.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Boolean mask of length ``n_samples``.
    """
    index = np.arange(n_samples)
    first = _nearest_sample(start_ms, sampling_frequency)
    last = _nearest_sample(end_ms, sampling_frequency)
    return (index >= first) & (index <= last)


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
        amplitude: Level during the step
        baseline: Baseline value (holding current or holding voltage)
        step_start: Time when the step begins in milliseconds
        step_duration: Duration of the step in milliseconds
        sampling_frequency: Sampling frequency in Hz

    Returns:
        Array of protocol values
    """
    num_points = _nearest_sample(duration, sampling_frequency) + 1
    protocol_array = np.full(num_points, baseline, dtype=float)
    step_mask = _window_mask(
        num_points, step_start, step_start + step_duration, sampling_frequency
    )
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

    The ramp is ``start_value`` at its first sample and ``end_value`` at its
    last.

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
    num_points = _nearest_sample(duration, sampling_frequency) + 1
    protocol_array = np.full(num_points, baseline, dtype=float)
    ramp_end = ramp_start + ramp_duration
    first = _nearest_sample(ramp_start, sampling_frequency)
    last = _nearest_sample(ramp_end, sampling_frequency)
    ramp_mask = _window_mask(num_points, ramp_start, ramp_end, sampling_frequency)
    fraction = (np.flatnonzero(ramp_mask) - first) / (last - first)
    protocol_array[ramp_mask] = start_value + (end_value - start_value) * fraction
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

    Pulses repeat from ``train_start`` until the end of the sweep. Each pulse
    starts at the sample nearest ``train_start + k * pulse_interval``, so
    rounding does not accumulate along the train; a pulse that would start on
    the last sample of the sweep is not drawn.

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
    num_points = _nearest_sample(duration, sampling_frequency) + 1
    protocol_array = np.full(num_points, baseline, dtype=float)
    pulse_index = 0
    while True:
        pulse_start = train_start + pulse_index * pulse_interval
        if _nearest_sample(pulse_start, sampling_frequency) >= num_points - 1:
            break
        pulse_mask = _window_mask(
            num_points, pulse_start, pulse_start + pulse_width, sampling_frequency
        )
        protocol_array[pulse_mask] = pulse_amplitude
        pulse_index += 1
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
