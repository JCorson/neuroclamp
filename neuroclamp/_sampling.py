"""The sample grid shared by protocols and simulation results.

Every sample-time axis in the library is built by :func:`_sample_times`: the
sample at index ``i`` is at ``i * (1000 / sampling_frequency)`` ms. The
protocol records and the simulator both use it, so a protocol's ``time_ms``
is identical to the ``"time"`` field of the result simulated from it. Times
that are not on the grid are rounded to the nearest sample by
:func:`_nearest_sample`.
"""

import math

import numpy as np


def _sample_times(n_samples: int, sampling_frequency: float) -> np.ndarray:
    """Return the time of each sample of a sweep, starting at 0.

    This is the only constructor of a sample-time axis in the library.

    Args:
        n_samples: Number of samples.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        1-D array of ``n_samples`` times in ms, spaced at exactly the sampling
        interval.
    """
    return np.arange(n_samples) * (1000.0 / sampling_frequency)


def _sample_time(index: int, sampling_frequency: float) -> float:
    """Return the time of one sample.

    The result is the same float64 product as ``_sample_times(n,
    sampling_frequency)[index]``, so it is a member of every time axis long
    enough to hold the sample.

    Args:
        index: Sample index, counted from 0.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Time of the sample in ms.
    """
    return index * (1000.0 / sampling_frequency)


def _nearest_sample(time_ms: float, sampling_frequency: float) -> int:
    """Return the index of the sample nearest a time.

    The time is multiplied by the sampling frequency rather than divided by
    the sampling interval, so a time that is a whole number of samples gives
    that number exactly (0.3 ms at 40 kHz is sample 12, where
    ``0.3 / 0.025`` would give 11.999999999999998). A time exactly half-way
    between two samples rounds up, so a window of a given duration spans the
    same number of samples wherever it starts.

    Args:
        time_ms: Time in ms from the start of the sweep.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Index of the nearest sample.
    """
    return math.floor(time_ms * sampling_frequency / 1000.0 + 0.5)
