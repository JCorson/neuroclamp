"""Stimulation protocols for current and voltage clamp experiments.

Each protocol type is a frozen record that checks its parameters and builds
its stimulus from them. ``build_current_protocol`` and
``build_voltage_protocol`` choose the record by protocol-type name.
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
]
