"""A built clamp protocol that keeps its timing and step levels.

:func:`~neuroclamp.protocols.build_current_protocol` and
:func:`~neuroclamp.protocols.build_voltage_protocol` return a bare stimulus
array. :class:`ClampProtocol` keeps that array together with what an analysis
needs to read the recording: the clamp mode, the protocol type, the parameters
it was built from, the stimulus window and the level of each sweep.
"""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    CURRENT_PROTOCOLS,
    INACTIVATION_PROTOCOL,
    SIM_SAMPLING_FREQ,
    VOLTAGE_CLAMP,
    VOLTAGE_PROTOCOLS,
)
from .builders import _step_levels, build_current_protocol, build_voltage_protocol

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

    Build one with :func:`current_clamp_protocol` or
    :func:`voltage_clamp_protocol`. The windows are ``(start, end)`` times in
    ms from the start of the sweep, both ends included, so they unpack
    directly into the window arguments of the analysis functions.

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
    def duration_ms(self) -> float:
        """Total sweep duration in ms: pre-stimulus, stimulus and post-stimulus."""
        return float(
            self.parameters["pre_stimulus_duration"]
            + self.parameters["stimulus_duration"]
            + self.parameters["post_stimulus_duration"]
        )

    @property
    def time_ms(self) -> np.ndarray:
        """Time of each stimulus sample in ms, starting at 0."""
        return np.linspace(0.0, self.duration_ms, self.stimulus.shape[1])


def current_clamp_protocol(
    protocol_type: str,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
    **parameters: Any,
) -> ClampProtocol:
    """Build a current-clamp protocol record.

    Takes the same arguments as
    :func:`~neuroclamp.protocols.build_current_protocol`, which documents each
    parameter, and builds the same stimulus.

    Args:
        protocol_type: A member of ``CURRENT_PROTOCOLS``.
        sampling_frequency: Sampling frequency in Hz. The default is the
            simulator's rate, which :func:`~neuroclamp.simulate_protocol`
            requires.
        **parameters: Keyword arguments of ``build_current_protocol``. A
            Noise protocol without a ``seed`` gets a random one, which the
            record keeps so the stimulus can be rebuilt.

    Returns:
        The protocol record.

    Raises:
        TypeError: If a keyword is not a parameter of
            ``build_current_protocol``.
        ValueError: If the protocol type or parameters are invalid.
    """
    if protocol_type == "Noise" and parameters.get("seed") is None:
        parameters["seed"] = int(np.random.default_rng().integers(2**31))
    return _make_protocol(
        CURRENT_CLAMP,
        build_current_protocol,
        protocol_type,
        sampling_frequency,
        parameters,
    )


def voltage_clamp_protocol(
    protocol_type: str,
    sampling_frequency: float = SIM_SAMPLING_FREQ,
    **parameters: Any,
) -> ClampProtocol:
    """Build a voltage-clamp protocol record.

    Takes the same arguments as
    :func:`~neuroclamp.protocols.build_voltage_protocol`, which documents each
    parameter, and builds the same stimulus.

    Args:
        protocol_type: A member of ``VOLTAGE_PROTOCOLS``.
        sampling_frequency: Sampling frequency in Hz. The default is the
            simulator's rate, which :func:`~neuroclamp.simulate_protocol`
            requires.
        **parameters: Keyword arguments of ``build_voltage_protocol``.

    Returns:
        The protocol record.

    Raises:
        TypeError: If a keyword is not a parameter of
            ``build_voltage_protocol``.
        ValueError: If the protocol type or parameters are invalid.
    """
    return _make_protocol(
        VOLTAGE_CLAMP,
        build_voltage_protocol,
        protocol_type,
        sampling_frequency,
        parameters,
    )


def _make_protocol(
    clamp_mode: str,
    builder: Callable[..., np.ndarray],
    protocol_type: str,
    sampling_frequency: float,
    parameters: dict[str, Any],
) -> ClampProtocol:
    """Build a stimulus with ``builder`` and record it with its timing.

    Args:
        clamp_mode: ``CURRENT_CLAMP`` or ``VOLTAGE_CLAMP``.
        builder: ``build_current_protocol`` or ``build_voltage_protocol``.
        protocol_type: Protocol type passed to the builder.
        sampling_frequency: Sampling frequency in Hz.
        parameters: The other keyword arguments of the builder.

    Returns:
        The protocol record.

    Raises:
        TypeError: If a keyword is not a parameter of ``builder``.
        ValueError: If the builder rejects the protocol type or parameters.
    """
    bound = inspect.signature(builder).bind(
        protocol_type, sampling_frequency, **parameters
    )
    bound.apply_defaults()
    stimulus = builder(*bound.args, **bound.kwargs)
    full = {
        name: value
        for name, value in bound.arguments.items()
        if name not in ("protocol_type", "sampling_frequency")
    }
    pre = float(full["pre_stimulus_duration"])
    stim = float(full["stimulus_duration"])
    total = pre + stim + float(full["post_stimulus_duration"])
    prepulse_window: tuple[float, float] | None = None
    test_window: tuple[float, float] | None = None
    levels: tuple[float | None, ...]
    if protocol_type == "Step" or protocol_type == INACTIVATION_PROTOCOL:
        levels = tuple(
            float(level)
            for level in _step_levels(
                full["min_stimulus"], full["max_stimulus"], full["stimulus_step"]
            )
        )
    else:
        levels = (None,) * stimulus.shape[0]
    if protocol_type == INACTIVATION_PROTOCOL:
        prepulse_window = (0.0, pre)
        test_window = (pre, pre + stim)
    if protocol_type == "Pulse Train":
        # The pulses repeat from the train start to the end of the recording;
        # the builder does not use stimulus_duration for this waveform.
        window = (pre, total)
    elif protocol_type in _FILL_WHEN_ZERO_DURATION and stim == 0.0:
        window = (pre, total)
    else:
        window = (pre, pre + stim)
    return ClampProtocol(
        clamp_mode=clamp_mode,
        protocol_type=protocol_type,
        parameters=full,
        stimulus=stimulus,
        sampling_frequency=float(sampling_frequency),
        stimulus_window_ms=window,
        step_levels=levels,
        prepulse_window_ms=prepulse_window,
        test_window_ms=test_window,
    )
