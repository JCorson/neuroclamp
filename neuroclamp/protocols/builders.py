"""Pure functions for building simulation protocols.

These functions take explicit parameters and return a
:class:`~neuroclamp.protocols.ClampProtocol`: a 2-D stimulus array of shape
``(n_sweeps, n_samples)`` with its stimulus window and step levels.
"""

import logging

import numpy as np

from ..constants import CURRENT_CLAMP, SIM_SAMPLING_FREQ, VOLTAGE_CLAMP
from .clamp_protocol import ClampProtocol, _protocol_record
from .common import _step_levels
from .current import (
    chirp_current,
    noise_current,
    pulse_train,
    ramp_current,
    sinusoidal_current,
    step_current,
)
from .voltage import (
    pulse_train_voltage,
    ramp_voltage,
    step_voltage,
)

logger = logging.getLogger(__name__)


def build_current_protocol(
    protocol_type: str,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
    pre_stimulus_duration: float = 10.0,
    stimulus_duration: float = 30.0,
    post_stimulus_duration: float = 10.0,
    min_stimulus: float = 10.0,
    max_stimulus: float = 10.0,
    stimulus_step: float = 0.0,
    start_current: float = 0.0,
    end_current: float = 15.0,
    pulse_amplitude: float = 10.0,
    pulse_width: float = 2.0,
    pulse_interval: float = 10.0,
    dc_offset: float = 8.0,
    amplitude: float = 4.0,
    frequency: float = 50.0,
    start_frequency: float = 1.0,
    end_frequency: float = 100.0,
    mean_current: float = 8.0,
    std_current: float = 2.0,
    seed: int | None = None,
) -> ClampProtocol:
    """Build a current clamp protocol from explicit parameters.

    Args:
        protocol_type: One of "Step", "Ramp", "Pulse Train", "Sinusoidal",
            "Chirp", or "Noise".
        sampling_frequency: Sampling frequency in Hz.  The default is the
            simulator's rate, which :func:`~neuroclamp.simulate_protocol`
            requires.
        pre_stimulus_duration: Duration before the stimulus in ms.
        stimulus_duration: Duration of the stimulus in ms.
        post_stimulus_duration: Duration after the stimulus in ms.
        min_stimulus: Step current amplitude in µA/cm² for a single-step, or
            minimum current when running a multi-sweep range.
        max_stimulus: Maximum current for multi-sweep range in µA/cm².  Must
            be >= min_stimulus.
        stimulus_step: Step size for multi-sweep range in µA/cm².  Use 0.0
            (or set min_stimulus == max_stimulus) for a single-step protocol.
        start_current: Ramp start current in µA/cm².
        end_current: Ramp end current in µA/cm².
        pulse_amplitude: Pulse amplitude in µA/cm².
        pulse_width: Pulse width in ms.
        pulse_interval: Interval between pulse starts in ms.
        dc_offset: DC offset for sinusoidal/chirp in µA/cm².
        amplitude: AC amplitude for sinusoidal/chirp in µA/cm².
        frequency: Sinusoidal frequency in Hz.
        start_frequency: Chirp start frequency in Hz.
        end_frequency: Chirp end frequency in Hz.
        mean_current: Noise mean current in µA/cm².
        std_current: Noise standard deviation in µA/cm².
        seed: Random seed for the "Noise" protocol.  ``None`` draws a new
            seed on every call, which the returned protocol records in its
            ``parameters`` so the noise can be rebuilt.

    Returns:
        The protocol.  Its ``stimulus`` has shape ``(n_sweeps, n_samples)``:
        one row for a single-sweep protocol, and one row per current level for
        a multi-sweep Step protocol.

    Raises:
        ValueError: If protocol_type is unrecognized or parameters are invalid.
    """
    if protocol_type == "Noise" and seed is None:
        seed = int(np.random.default_rng().integers(2**31))
    total_duration = pre_stimulus_duration + stimulus_duration + post_stimulus_duration
    sweeps: list[np.ndarray]
    if protocol_type == "Step":
        if stimulus_step < 0.0:
            raise ValueError("stimulus_step must be >= 0.0")
        if min_stimulus > max_stimulus:
            raise ValueError(
                f"min_stimulus ({min_stimulus}) must be"
                f" <= max_stimulus ({max_stimulus})"
            )
        if min_stimulus != max_stimulus and stimulus_step == 0.0:
            raise ValueError(
                "stimulus_step must be > 0.0 when min_stimulus != max_stimulus"
            )
        sweeps = [
            step_current(
                duration=total_duration,
                current_amplitude=float(current),
                step_start=pre_stimulus_duration,
                step_duration=stimulus_duration,
                sampling_frequency=sampling_frequency,
            )
            for current in _step_levels(min_stimulus, max_stimulus, stimulus_step)
        ]
    elif protocol_type == "Ramp":
        sweeps = [
            ramp_current(
                duration=total_duration,
                start_current=start_current,
                end_current=end_current,
                ramp_start=pre_stimulus_duration,
                ramp_duration=stimulus_duration,
                sampling_frequency=sampling_frequency,
            )
        ]
    elif protocol_type == "Pulse Train":
        sweeps = [
            pulse_train(
                duration=total_duration,
                pulse_amplitude=pulse_amplitude,
                pulse_width=pulse_width,
                pulse_interval=pulse_interval,
                train_start=pre_stimulus_duration,
                sampling_frequency=sampling_frequency,
            )
        ]
    elif protocol_type == "Sinusoidal":
        sweeps = [
            sinusoidal_current(
                duration=total_duration,
                dc_offset=dc_offset,
                amplitude=amplitude,
                frequency=frequency,
                stimulus_start=pre_stimulus_duration,
                stimulus_duration=stimulus_duration,
                sampling_frequency=sampling_frequency,
            )
        ]
    elif protocol_type == "Chirp":
        sweeps = [
            chirp_current(
                duration=total_duration,
                dc_offset=dc_offset,
                amplitude=amplitude,
                start_frequency=start_frequency,
                end_frequency=end_frequency,
                stimulus_start=pre_stimulus_duration,
                stimulus_duration=stimulus_duration,
                sampling_frequency=sampling_frequency,
            )
        ]
    elif protocol_type == "Noise":
        sweeps = [
            noise_current(
                duration=total_duration,
                mean_current=mean_current,
                std_current=std_current,
                stimulus_start=pre_stimulus_duration,
                stimulus_duration=stimulus_duration,
                sampling_frequency=sampling_frequency,
                seed=seed,
            )
        ]
    else:
        raise ValueError(f"Unknown current protocol type: {protocol_type!r}")
    logger.debug(
        "build_current_protocol: type=%r total_duration=%.1f ms sweeps=%d",
        protocol_type,
        total_duration,
        len(sweeps),
    )
    parameters = {
        "pre_stimulus_duration": pre_stimulus_duration,
        "stimulus_duration": stimulus_duration,
        "post_stimulus_duration": post_stimulus_duration,
        "min_stimulus": min_stimulus,
        "max_stimulus": max_stimulus,
        "stimulus_step": stimulus_step,
        "start_current": start_current,
        "end_current": end_current,
        "pulse_amplitude": pulse_amplitude,
        "pulse_width": pulse_width,
        "pulse_interval": pulse_interval,
        "dc_offset": dc_offset,
        "amplitude": amplitude,
        "frequency": frequency,
        "start_frequency": start_frequency,
        "end_frequency": end_frequency,
        "mean_current": mean_current,
        "std_current": std_current,
        "seed": seed,
    }
    return _protocol_record(
        CURRENT_CLAMP, protocol_type, sampling_frequency, parameters, np.array(sweeps)
    )


def build_voltage_protocol(
    protocol_type: str,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
    pre_stimulus_duration: float = 10.0,
    stimulus_duration: float = 30.0,
    post_stimulus_duration: float = 10.0,
    holding_voltage: float = -70.0,
    start_voltage: float = -70.0,
    end_voltage: float = 40.0,
    pulse_amplitude: float = 20.0,
    pulse_width: float = 2.0,
    pulse_interval: float = 10.0,
    test_pulse_voltage: float = 0.0,
    min_stimulus: float = 0.0,
    max_stimulus: float = 0.0,
    stimulus_step: float = 0.0,
) -> ClampProtocol:
    """Build a voltage clamp protocol from explicit parameters.

    Args:
        protocol_type: One of "Step", "Ramp", "Pulse Train", or "Inactivation".
        sampling_frequency: Sampling frequency in Hz.  The default is the
            simulator's rate, which :func:`~neuroclamp.simulate_protocol`
            requires.
        pre_stimulus_duration: Duration before the stimulus in ms.  For the
            "Inactivation" protocol this is the conditioning prepulse duration.
        stimulus_duration: Duration of the stimulus in ms.  For the
            "Inactivation" protocol this is the fixed test-pulse duration.
        post_stimulus_duration: Duration after the stimulus in ms.
        holding_voltage: Holding voltage in mV.  Ignored by the "Inactivation"
            protocol, which uses each sweep's conditioning prepulse as the
            holding level.
        start_voltage: Ramp start voltage in mV.
        end_voltage: Ramp end voltage in mV.
        pulse_amplitude: Pulse amplitude in mV.
        pulse_width: Pulse width in ms.
        pulse_interval: Interval between pulse starts in ms.
        test_pulse_voltage: Fixed test-pulse voltage in mV for the
            "Inactivation" two-pulse protocol.  The swept ``min_stimulus`` /
            ``max_stimulus`` / ``stimulus_step`` range then specifies the
            conditioning prepulse voltage applied as each sweep's holding level.
        min_stimulus: Step voltage amplitude in mV for a single-step, or
            minimum voltage when running a multi-sweep range.  For the
            "Inactivation" protocol this is the most-hyperpolarized prepulse.
        max_stimulus: Maximum voltage for multi-sweep range in mV.  Must
            be >= min_stimulus.  For the "Inactivation" protocol this is the
            most-depolarized prepulse.
        stimulus_step: Step size for multi-sweep range in mV.  Use 0.0
            (or set min_stimulus == max_stimulus) for a single-step protocol.
            Must be > 0.0 for the "Inactivation" protocol, which is inherently
            multi-sweep.

    Returns:
        The protocol.  Its ``stimulus`` has shape ``(n_sweeps, n_samples)``:
        one row for a single-sweep protocol, one row per voltage level for a
        multi-sweep Step protocol, and one row per conditioning prepulse
        voltage for the "Inactivation" protocol.

    Raises:
        ValueError: If protocol_type is unrecognized or parameters are invalid.
    """
    total_duration = pre_stimulus_duration + stimulus_duration + post_stimulus_duration
    sweeps: list[np.ndarray]
    if protocol_type == "Step":
        if stimulus_step < 0.0:
            raise ValueError("stimulus_step must be >= 0.0")
        if min_stimulus > max_stimulus:
            raise ValueError(
                f"min_stimulus ({min_stimulus}) must be"
                f" <= max_stimulus ({max_stimulus})"
            )
        if min_stimulus != max_stimulus and stimulus_step == 0.0:
            raise ValueError(
                "stimulus_step must be > 0.0 when min_stimulus != max_stimulus"
            )
        sweeps = [
            step_voltage(
                duration=total_duration,
                voltage_amplitude=float(voltage),
                step_start=pre_stimulus_duration,
                step_duration=stimulus_duration,
                holding_voltage=holding_voltage,
                sampling_frequency=sampling_frequency,
            )
            for voltage in _step_levels(min_stimulus, max_stimulus, stimulus_step)
        ]
    elif protocol_type == "Ramp":
        sweeps = [
            ramp_voltage(
                duration=total_duration,
                start_voltage=start_voltage,
                end_voltage=end_voltage,
                ramp_start=pre_stimulus_duration,
                ramp_duration=stimulus_duration,
                holding_voltage=holding_voltage,
                sampling_frequency=sampling_frequency,
            )
        ]
    elif protocol_type == "Pulse Train":
        sweeps = [
            pulse_train_voltage(
                duration=total_duration,
                pulse_amplitude=pulse_amplitude,
                pulse_width=pulse_width,
                pulse_interval=pulse_interval,
                train_start=pre_stimulus_duration,
                holding_voltage=holding_voltage,
                sampling_frequency=sampling_frequency,
            )
        ]
    elif protocol_type == "Inactivation":
        # Two-pulse steady-state-inactivation protocol: each sweep holds at a
        # different conditioning prepulse voltage (the swept min/max/step range)
        # for the pre-stimulus duration, then steps to the fixed
        # test_pulse_voltage for the stimulus duration, then returns to the
        # prepulse level.  Built from ordinary step_voltage arrays so the
        # standard I-V analysis can extract the test-pulse peak current per
        # sweep over the [pre, pre + stimulus] window.  Unlike "Step", a
        # single sweep is rejected — there is no inactivation curve to measure.
        if stimulus_step < 0.0:
            raise ValueError("stimulus_step must be >= 0.0")
        if min_stimulus > max_stimulus:
            raise ValueError(
                f"min_stimulus ({min_stimulus}) must be"
                f" <= max_stimulus ({max_stimulus})"
            )
        if min_stimulus == max_stimulus:
            raise ValueError(
                "Inactivation protocol requires a conditioning prepulse range "
                "(min_stimulus must differ from max_stimulus)"
            )
        if stimulus_step == 0.0:
            raise ValueError(
                "stimulus_step must be > 0.0 for the Inactivation protocol"
            )
        prepulse_voltages = _step_levels(min_stimulus, max_stimulus, stimulus_step)
        sweeps = [
            step_voltage(
                duration=total_duration,
                voltage_amplitude=test_pulse_voltage,
                step_start=pre_stimulus_duration,
                step_duration=stimulus_duration,
                holding_voltage=float(prepulse),
                sampling_frequency=sampling_frequency,
            )
            for prepulse in prepulse_voltages
        ]
    else:
        raise ValueError(f"Unknown voltage protocol type: {protocol_type!r}")
    logger.debug(
        "build_voltage_protocol: type=%r total_duration=%.1f ms sweeps=%d",
        protocol_type,
        total_duration,
        len(sweeps),
    )
    parameters = {
        "pre_stimulus_duration": pre_stimulus_duration,
        "stimulus_duration": stimulus_duration,
        "post_stimulus_duration": post_stimulus_duration,
        "holding_voltage": holding_voltage,
        "start_voltage": start_voltage,
        "end_voltage": end_voltage,
        "pulse_amplitude": pulse_amplitude,
        "pulse_width": pulse_width,
        "pulse_interval": pulse_interval,
        "test_pulse_voltage": test_pulse_voltage,
        "min_stimulus": min_stimulus,
        "max_stimulus": max_stimulus,
        "stimulus_step": stimulus_step,
    }
    return _protocol_record(
        VOLTAGE_CLAMP, protocol_type, sampling_frequency, parameters, np.array(sweeps)
    )
