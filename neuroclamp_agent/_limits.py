"""Limits on the protocols a run may use.

They keep a mistaken request from producing a run that takes minutes or
gigabytes, and reject values the builders would accept without complaint.
"""

import math
from collections.abc import Mapping

import numpy as np

from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    INACTIVATION_PROTOCOL,
    SIM_SAMPLING_FREQ,
    SINUSOIDAL_PROTOCOL,
    STEP_PROTOCOL,
    VOLTAGE_CLAMP,
)

from .results import ToolError

#: Longest sweep in ms.
MAX_SWEEP_DURATION_MS: float = 10_000.0

#: Most sweeps in one run.
MAX_SWEEPS: int = 64

#: Longest run, summed over its sweeps, in ms.
MAX_RUN_DURATION_MS: float = 60_000.0

#: Largest command voltage magnitude in mV.
MAX_VOLTAGE_MV: float = 200.0

#: Largest injected current magnitude in µA/cm².
MAX_CURRENT_UA_PER_CM2: float = 1000.0

#: Membrane voltage magnitude in mV at which the integrator holds a
#: current-clamp trace.  A trace that reaches it is not a solution of the
#: model: it is cut off, and can swing between the two bounds in a way that
#: looks like spiking.  The limits above do not prevent this, because the
#: current that causes it depends on the neuron, so finished runs are checked.
VOLTAGE_BOUND_MV: float = 150.0


def reaches_voltage_bound(voltage: np.ndarray) -> bool:
    """Return whether a current-clamp trace is cut off at the voltage limit.

    Args:
        voltage: Membrane voltage in mV, of any shape.

    Returns:
        Whether any sample reaches :data:`VOLTAGE_BOUND_MV` or is not a number.
    """
    return not bool(np.all(np.abs(voltage) < VOLTAGE_BOUND_MV))


_DURATIONS = ("pre_stimulus_duration", "stimulus_duration", "post_stimulus_duration")
_TIMES = (*_DURATIONS, "pulse_width", "pulse_interval")
_FREQUENCIES = ("frequency", "start_frequency", "end_frequency")


def check_protocol(
    clamp_mode: str, protocol_type: str, params: Mapping[str, float]
) -> ToolError | None:
    """Check a fully resolved set of builder values against the limits.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        protocol_type: Waveform type.
        params: Every builder value except the type and sampling frequency.

    Returns:
        ``None`` when the protocol is within the limits, otherwise the error.
    """
    for name, value in params.items():
        if not math.isfinite(value):
            return _out_of_range(f"{name} must be finite, got {value!r}.")

    durations = [params[name] for name in _DURATIONS]
    total = sum(durations)
    if min(durations) < 0 or not 1.0 <= total <= MAX_SWEEP_DURATION_MS:
        return _out_of_range(
            "Durations must not be negative and must add up to between 1 and "
            f"{MAX_SWEEP_DURATION_MS:g} ms, got {total:g} ms."
        )

    if (
        protocol_type in (CHIRP_PROTOCOL, SINUSOIDAL_PROTOCOL)
        and params["stimulus_duration"] <= 0
    ):
        return _out_of_range(f"A {protocol_type} needs a positive stimulus_duration.")

    error = _check_levels(clamp_mode, params)
    if error is not None:
        return error

    if params["pulse_width"] <= 0 or params["pulse_interval"] < 0.1:
        return _out_of_range(
            "pulse_width must be positive and pulse_interval at least 0.1 ms."
        )

    if protocol_type in (STEP_PROTOCOL, INACTIVATION_PROTOCOL):
        span = params["max_stimulus"] - params["min_stimulus"]
        step = params["stimulus_step"]
        if span > 0 and step > 0:
            # Compared before rounding: a tiny step makes the ratio overflow int.
            ratio = span / step
            sweeps = round(ratio) + 1 if ratio < MAX_SWEEPS else MAX_SWEEPS + 1
            if sweeps > MAX_SWEEPS:
                return _out_of_range(f"A run is limited to {MAX_SWEEPS} sweeps.")
            if sweeps * total > MAX_RUN_DURATION_MS:
                return _out_of_range(
                    f"A run is limited to {MAX_RUN_DURATION_MS:g} ms over all "
                    f"sweeps, got {sweeps} sweeps of {total:g} ms."
                )
    return None


def _check_levels(clamp_mode: str, params: Mapping[str, float]) -> ToolError | None:
    """Check the amplitudes and frequencies of a protocol.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        params: Every builder value except the type and sampling frequency.

    Returns:
        ``None`` when they are within the limits, otherwise the error.
    """
    if clamp_mode == VOLTAGE_CLAMP:
        limit, unit = MAX_VOLTAGE_MV, "mV"
    else:
        limit, unit = MAX_CURRENT_UA_PER_CM2, "µA/cm²"
    nyquist = SIM_SAMPLING_FREQ / 2
    for name, value in params.items():
        if name in _FREQUENCIES:
            if not 0 < value <= nyquist:
                return _out_of_range(f"{name} must be above 0 and at most {nyquist:g}.")
        elif name not in _TIMES and abs(value) > limit:
            return _out_of_range(f"{name} must be within ±{limit:g} {unit}.")
    return None


def _out_of_range(message: str) -> ToolError:
    """Build an out-of-range error.

    Args:
        message: What was out of range.

    Returns:
        The error.
    """
    return ToolError("out_of_range", message)


#: Most spikes, inter-spike intervals or bursts a spike-analysis tool lists
#: for one sweep when asked for per-sweep detail.  A spike record is about
#: 250 bytes of JSON, so ten per sweep keeps the detail of a few sweeps to a
#: few kilobytes; counts and means still cover every spike, and a caller that
#: needs more of one sweep narrows the run to it.
MAX_SPIKES_PER_SWEEP: int = 10

#: Points a trace summary returns unless asked for another number.
DEFAULT_TRACE_POINTS: int = 200

#: Most points a trace summary returns.
MAX_TRACE_POINTS: int = 500

#: Most frequencies an impedance report lists when asked for the spectrum.
#: The ``Frequency Response`` preset gives 100 over its band, so it is listed
#: whole, while a long, wide chirp's thousand or so are thinned evenly.
MAX_SPECTRUM_POINTS: int = 100
