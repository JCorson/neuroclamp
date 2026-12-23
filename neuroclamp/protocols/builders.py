"""Build a clamp protocol by protocol-type name.

:func:`build_current_protocol` and :func:`build_voltage_protocol` take every
parameter of every protocol type of their clamp mode, so a caller that picks
the type by name, such as a preset or the UI, can pass one set of keyword
arguments. Each returns the :class:`~neuroclamp.protocols.ClampProtocol`
subclass for the type, built from the parameters that type uses.
"""

import dataclasses
import logging
from typing import Any

import numpy as np

from ..constants import SIM_SAMPLING_FREQ
from .clamp_protocol import (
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
)

logger = logging.getLogger(__name__)

_CURRENT_PROTOCOL_CLASSES: dict[str, type[ClampProtocol]] = {
    cls.protocol_type: cls
    for cls in (
        CurrentStepProtocol,
        CurrentRampProtocol,
        CurrentPulseTrainProtocol,
        SinusoidalProtocol,
        ChirpProtocol,
        NoiseProtocol,
    )
}

_VOLTAGE_PROTOCOL_CLASSES: dict[str, type[ClampProtocol]] = {
    cls.protocol_type: cls
    for cls in (
        VoltageStepProtocol,
        VoltageRampProtocol,
        VoltagePulseTrainProtocol,
        InactivationProtocol,
    )
}


def _build(cls: type[ClampProtocol], values: dict[str, Any]) -> ClampProtocol:
    """Build a protocol record from the values of the fields it has.

    Args:
        cls: The protocol record class.
        values: A value for every field of ``cls`` and possibly others, which
            are ignored.

    Returns:
        The protocol record.
    """
    protocol = cls(
        **{f.name: values[f.name] for f in dataclasses.fields(cls) if f.init}
    )
    logger.debug(
        "built %s protocol: type=%r sweeps=%d",
        protocol.clamp_mode,
        protocol.protocol_type,
        protocol.n_sweeps,
    )
    return protocol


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
    holding_current: float = 0.0,
) -> ClampProtocol:
    """Build a current clamp protocol from explicit parameters.

    Args:
        protocol_type: One of "Step", "Ramp", "Pulse Train", "Sinusoidal",
            "Chirp", or "Noise".
        sampling_frequency: Sampling frequency in Hz.  The default is the
            simulator's rate, so the protocol's time axis matches the
            simulated one.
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
            seed on every call, which the returned protocol records as its
            ``seed`` so the noise can be rebuilt.
        holding_current: Steady current in µA/cm² injected throughout every
            sweep of a "Step" protocol, for example to keep a pacemaking
            neuron silent.  Each step is added to it.  Other types ignore it.

    Returns:
        The protocol record for ``protocol_type``, such as a
        :class:`~neuroclamp.protocols.CurrentStepProtocol` for "Step".  It
        keeps the parameters that type uses.  Its ``stimulus`` has shape
        ``(n_sweeps, n_samples)``: one row for a single-sweep protocol, and
        one row per current level for a multi-sweep Step protocol.

    Raises:
        ValueError: If protocol_type is unrecognized or parameters are invalid.
    """
    cls = _CURRENT_PROTOCOL_CLASSES.get(protocol_type)
    if cls is None:
        raise ValueError(f"Unknown current protocol type: {protocol_type!r}")
    if cls is NoiseProtocol and seed is None:
        seed = int(np.random.default_rng().integers(2**31))
    return _build(
        cls,
        {
            "sampling_frequency": sampling_frequency,
            "pre_stimulus_duration": pre_stimulus_duration,
            "stimulus_duration": stimulus_duration,
            "post_stimulus_duration": post_stimulus_duration,
            "min_stimulus": min_stimulus,
            "max_stimulus": max_stimulus,
            "stimulus_step": stimulus_step,
            "holding_current": holding_current,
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
        },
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
            simulator's rate, so the protocol's time axis matches the
            simulated one.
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
        The protocol record for ``protocol_type``, such as an
        :class:`~neuroclamp.protocols.InactivationProtocol` for
        "Inactivation".  It keeps the parameters that type uses.  Its
        ``stimulus`` has shape ``(n_sweeps, n_samples)``: one row for a
        single-sweep protocol, one row per voltage level for a multi-sweep
        Step protocol, and one row per conditioning prepulse voltage for the
        "Inactivation" protocol.

    Raises:
        ValueError: If protocol_type is unrecognized or parameters are invalid.
    """
    cls = _VOLTAGE_PROTOCOL_CLASSES.get(protocol_type)
    if cls is None:
        raise ValueError(f"Unknown voltage protocol type: {protocol_type!r}")
    return _build(
        cls,
        {
            "sampling_frequency": sampling_frequency,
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
        },
    )
