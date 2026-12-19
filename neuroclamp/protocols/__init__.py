"""Protocol generation utilities for both current and voltage clamp experiments.

This package provides functions to generate typical stimulation protocols
that can be used with current and voltage clamp simulations.
"""

from .builders import build_current_protocol, build_voltage_protocol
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

__all__ = [
    # Protocol builders
    "build_current_protocol",
    "build_voltage_protocol",
    # Protocol records
    "ClampProtocol",
    "CurrentStepProtocol",
    "CurrentRampProtocol",
    "CurrentPulseTrainProtocol",
    "SinusoidalProtocol",
    "ChirpProtocol",
    "NoiseProtocol",
    "VoltageStepProtocol",
    "VoltageRampProtocol",
    "VoltagePulseTrainProtocol",
    "InactivationProtocol",
    # Current clamp protocols
    "step_current",
    "ramp_current",
    "pulse_train",
    "sinusoidal_current",
    "chirp_current",
    "noise_current",
    # Voltage clamp protocols
    "step_voltage",
    "ramp_voltage",
    "pulse_train_voltage",
]
