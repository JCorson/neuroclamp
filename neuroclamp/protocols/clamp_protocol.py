"""A built clamp protocol that keeps its timing and step levels.

:class:`ClampProtocol` keeps a stimulus array together with what an analysis
needs to read the recording: the clamp mode, the protocol type, the parameters
it was built from, the stimulus window and the level of each sweep.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    CURRENT_PROTOCOLS,
    INACTIVATION_PROTOCOL,
    VOLTAGE_CLAMP,
    VOLTAGE_PROTOCOLS,
)
from .common import _step_levels

_PROTOCOLS_BY_MODE: dict[str, list[str]] = {
    CURRENT_CLAMP: CURRENT_PROTOCOLS,
    VOLTAGE_CLAMP: VOLTAGE_PROTOCOLS,
}

#: Current-clamp waveforms that fill the rest of the recording when
#: ``stimulus_duration`` is 0.
_FILL_WHEN_ZERO_DURATION = frozenset({"Sinusoidal", CHIRP_PROTOCOL, "Noise"})


@dataclass(frozen=True, eq=False)
class ClampProtocol:
    """A built protocol: its stimulus array and the timing needed to analyze it.

    Build one with :func:`~neuroclamp.protocols.build_current_protocol` or
    :func:`~neuroclamp.protocols.build_voltage_protocol`. The windows are
    ``(start, end)`` times in ms from the start of the sweep, both ends
    included, so they unpack directly into the window arguments of the
    analysis functions.

    Attributes:
        clamp_mode: ``CURRENT_CLAMP`` or ``VOLTAGE_CLAMP``.
        protocol_type: A member of ``CURRENT_PROTOCOLS`` or
            ``VOLTAGE_PROTOCOLS`` for the clamp mode.
        parameters: Every builder keyword except ``protocol_type`` and
            ``sampling_frequency``, defaults included, read-only. For a Noise
            protocol ``seed`` is the seed the stimulus was drawn with.
        stimulus: Read-only array of shape ``(n_sweeps, n_samples)``, in
            µA/cm² for current clamp or mV for voltage clamp.
        sampling_frequency: Sampling frequency of ``stimulus`` in Hz.
        stimulus_window_ms: Window in which the stimulus is applied. For
            Inactivation it is the test pulse, the window the I-V and
            inactivation analyses measure.
        step_levels: The level of each sweep: the step amplitude of a Step
            family, the conditioning prepulse voltage of an Inactivation
            protocol, and ``None`` for waveforms without a single level.
        prepulse_window_ms: The conditioning prepulse of an Inactivation
            protocol; ``None`` for other types.
        test_window_ms: The test pulse of an Inactivation protocol; ``None``
            for other types.
    """

    clamp_mode: str
    protocol_type: str
    parameters: Mapping[str, Any]
    stimulus: np.ndarray
    sampling_frequency: float
    stimulus_window_ms: tuple[float, float]
    step_levels: tuple[float | None, ...]
    prepulse_window_ms: tuple[float, float] | None = None
    test_window_ms: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Check the record and freeze its parameters and stimulus.

        Raises:
            ValueError: If the clamp mode or protocol type is unknown, the
                stimulus is not 2-D, the levels do not match the sweeps, or
                the prepulse and test windows are set for anything other than
                an Inactivation protocol (or missing for one).
        """
        types = _PROTOCOLS_BY_MODE.get(self.clamp_mode)
        if types is None:
            raise ValueError(f"Unknown clamp mode: {self.clamp_mode!r}")
        if self.protocol_type not in types:
            raise ValueError(
                f"Unknown {self.clamp_mode} protocol type: {self.protocol_type!r}"
            )
        stimulus = np.array(self.stimulus, dtype=float)
        if stimulus.ndim != 2:
            raise ValueError(
                "stimulus must have shape (n_sweeps, n_samples), "
                f"got {stimulus.ndim} dimension(s)"
            )
        if len(self.step_levels) != stimulus.shape[0]:
            raise ValueError(
                f"{len(self.step_levels)} step levels for {stimulus.shape[0]} sweeps"
            )
        is_inactivation = self.protocol_type == INACTIVATION_PROTOCOL
        has_windows = (
            self.prepulse_window_ms is not None and self.test_window_ms is not None
        )
        is_bare = self.prepulse_window_ms is None and self.test_window_ms is None
        if (is_inactivation and not has_windows) or (
            not is_inactivation and not is_bare
        ):
            raise ValueError(
                "prepulse_window_ms and test_window_ms are set for, and only "
                "for, an Inactivation protocol"
            )
        stimulus.setflags(write=False)
        object.__setattr__(self, "stimulus", stimulus)
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "step_levels", tuple(self.step_levels))

    @property
    def n_sweeps(self) -> int:
        """Number of sweeps in the protocol."""
        return int(self.stimulus.shape[0])

    @property
    def time_ms(self) -> np.ndarray:
        """Time of each stimulus sample in ms, starting at 0.

        Samples are spaced at the sampling interval, as in the ``"time"``
        field of a simulation result.
        """
        return np.arange(self.stimulus.shape[1]) * (1000.0 / self.sampling_frequency)

    @property
    def duration_ms(self) -> float:
        """Time of the last stimulus sample in ms."""
        return float(self.time_ms[-1])


def _protocol_record(
    clamp_mode: str,
    protocol_type: str,
    sampling_frequency: float,
    parameters: Mapping[str, Any],
    stimulus: np.ndarray,
) -> ClampProtocol:
    """Record a built stimulus with its windows and step levels.

    Args:
        clamp_mode: ``CURRENT_CLAMP`` or ``VOLTAGE_CLAMP``.
        protocol_type: Protocol type the stimulus was built as.
        sampling_frequency: Sampling frequency in Hz.
        parameters: Every other builder argument, defaults included.
        stimulus: The built stimulus, of shape ``(n_sweeps, n_samples)``.

    Returns:
        The protocol record.
    """
    pre = float(parameters["pre_stimulus_duration"])
    stim = float(parameters["stimulus_duration"])
    total = pre + stim + float(parameters["post_stimulus_duration"])
    prepulse_window: tuple[float, float] | None = None
    test_window: tuple[float, float] | None = None
    levels: tuple[float | None, ...]
    if protocol_type == "Step" or protocol_type == INACTIVATION_PROTOCOL:
        levels = tuple(
            float(level)
            for level in _step_levels(
                parameters["min_stimulus"],
                parameters["max_stimulus"],
                parameters["stimulus_step"],
            )
        )
    else:
        levels = (None,) * stimulus.shape[0]
    if protocol_type == INACTIVATION_PROTOCOL:
        prepulse_window = (0.0, pre)
        test_window = (pre, pre + stim)
    if protocol_type == "Pulse Train":
        # The pulses repeat from the train start to the end of the sweep;
        # stimulus_duration only sets the sweep length.
        window = (pre, total)
    elif protocol_type in _FILL_WHEN_ZERO_DURATION and stim == 0.0:
        window = (pre, total)
    else:
        window = (pre, pre + stim)
    return ClampProtocol(
        clamp_mode=clamp_mode,
        protocol_type=protocol_type,
        parameters=parameters,
        stimulus=stimulus,
        sampling_frequency=float(sampling_frequency),
        stimulus_window_ms=window,
        step_levels=levels,
        prepulse_window_ms=prepulse_window,
        test_window_ms=test_window,
    )
