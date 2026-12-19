"""Shared helpers: stimuli built from the protocol records.

Many simulation tests need one current or voltage step rather than a family
of sweeps. ``current_step`` and ``voltage_step`` build a single-level
``CurrentStepProtocol`` or ``VoltageStepProtocol`` and return its one sweep as
a 1-D array, ready to pass to ``simulate_current_clamp`` or
``simulate_voltage_clamp``. ``timing`` and ``expected_length`` serve the
waveform tests of the records.
"""

import numpy as np

from neuroclamp import CurrentStepProtocol, VoltageStepProtocol
from neuroclamp.constants import SIM_SAMPLING_FREQ


def current_step(
    amplitude: float,
    *,
    stimulus_ms: float,
    pre_ms: float = 0.0,
    post_ms: float = 0.0,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
) -> np.ndarray:
    """Return one current step as a 1-D stimulus.

    Args:
        amplitude: Step amplitude in µA/cm²; the current is 0 outside the step.
        stimulus_ms: Duration of the step in ms.
        pre_ms: Duration before the step in ms.
        post_ms: Duration after the step in ms.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Current in µA/cm², one value per sample.
    """
    return CurrentStepProtocol(
        sampling_frequency=sampling_frequency,
        pre_stimulus_duration=pre_ms,
        stimulus_duration=stimulus_ms,
        post_stimulus_duration=post_ms,
        min_stimulus=amplitude,
        max_stimulus=amplitude,
        stimulus_step=0.0,
    ).stimulus[0]


def voltage_step(
    level: float,
    *,
    stimulus_ms: float,
    pre_ms: float = 0.0,
    post_ms: float = 0.0,
    holding_voltage: float = -70.0,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
) -> np.ndarray:
    """Return one voltage step from a holding potential as a 1-D command.

    Args:
        level: Step voltage in mV.
        stimulus_ms: Duration of the step in ms.
        pre_ms: Duration at the holding voltage before the step in ms.
        post_ms: Duration at the holding voltage after the step in ms.
        holding_voltage: Holding voltage before and after the step in mV.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Command voltage in mV, one value per sample.
    """
    return VoltageStepProtocol(
        sampling_frequency=sampling_frequency,
        pre_stimulus_duration=pre_ms,
        stimulus_duration=stimulus_ms,
        post_stimulus_duration=post_ms,
        holding_voltage=holding_voltage,
        min_stimulus=level,
        max_stimulus=level,
        stimulus_step=0.0,
    ).stimulus[0]


def timing(
    stimulus_ms: float,
    pre_ms: float = 0.0,
    post_ms: float = 0.0,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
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


def expected_length(duration: float, sampling_frequency: float) -> int:
    """Return the number of samples in a sweep, both ends included.

    Args:
        duration: Sweep duration in ms.
        sampling_frequency: Sampling frequency in Hz.

    Returns:
        Number of samples.
    """
    return int(duration / (1000.0 / sampling_frequency)) + 1
