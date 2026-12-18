"""Clamp protocols: one record type per protocol, holding its stimulus and timing.

Each protocol type has its own frozen record whose fields are that protocol's
parameters. The record builds its stimulus from them, so a protocol's
stimulus, stimulus window and step levels always agree with its parameters.
:func:`~neuroclamp.protocols.build_current_protocol` and
:func:`~neuroclamp.protocols.build_voltage_protocol` choose the record by
protocol-type name.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from functools import cached_property
from typing import ClassVar

import numpy as np

from ..constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    INACTIVATION_PROTOCOL,
    VOLTAGE_CLAMP,
)
from .common import _step_levels
from .current import (
    chirp_current,
    noise_current,
    pulse_train,
    ramp_current,
    sinusoidal_current,
    step_current,
)
from .voltage import pulse_train_voltage, ramp_voltage, step_voltage


@dataclass(frozen=True, eq=False, kw_only=True)
class ClampProtocol(ABC):
    """A built protocol: its parameters, stimulus and the timing to analyze it.

    Every protocol has a pre-stimulus, a stimulus and a post-stimulus period.
    Each subclass adds the parameters of one protocol type and builds the
    stimulus from them on first access. The parameters are checked when the
    record is created, so a record always has a stimulus that can be built.

    The windows are ``(start, end)`` times in ms from the start of the sweep,
    both ends included, so they unpack directly into the window arguments of
    the analysis functions.

    Attributes:
        clamp_mode: ``CURRENT_CLAMP`` or ``VOLTAGE_CLAMP``.
        protocol_type: The protocol's name in ``CURRENT_PROTOCOLS`` or
            ``VOLTAGE_PROTOCOLS``.
        sampling_frequency: Sampling frequency of the stimulus in Hz.
        pre_stimulus_duration: Duration before the stimulus in ms.
        stimulus_duration: Duration of the stimulus in ms.
        post_stimulus_duration: Duration after the stimulus in ms.
    """

    clamp_mode: ClassVar[str]
    protocol_type: ClassVar[str]

    sampling_frequency: float
    pre_stimulus_duration: float
    stimulus_duration: float
    post_stimulus_duration: float

    def __post_init__(self) -> None:
        """Check the parameters."""
        self._validate()

    def _validate(self) -> None:
        """Check the parameters every protocol shares.

        Subclasses extend this with the checks of their own parameters.

        Raises:
            ValueError: If a parameter is NaN or infinite, the sampling
                frequency is not positive, a duration is negative or the sweep
                has no length.
        """
        for parameter in fields(self):
            value = getattr(self, parameter.name)
            if not math.isfinite(value):
                raise ValueError(f"{parameter.name} must be finite, not {value}.")
        if self.sampling_frequency <= 0:
            raise ValueError("sampling_frequency must be positive.")
        for name in (
            "pre_stimulus_duration",
            "stimulus_duration",
            "post_stimulus_duration",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0.")
        if self._sweep_ms <= 0:
            raise ValueError("The total sweep duration must be positive.")

    @cached_property
    def stimulus(self) -> np.ndarray:
        """Read-only stimulus of shape ``(n_sweeps, n_samples)``.

        In µA/cm² for current clamp or mV for voltage clamp.
        """
        stimulus = np.array(self._build_stimulus(), dtype=float)
        stimulus.setflags(write=False)
        return stimulus

    @abstractmethod
    def _build_stimulus(self) -> np.ndarray:
        """Build the stimulus from the protocol's parameters.

        Returns:
            Array of shape ``(n_sweeps, n_samples)``.
        """

    @property
    def _sweep_ms(self) -> float:
        """Nominal sweep length in ms: pre-stimulus, stimulus and post-stimulus."""
        return (
            self.pre_stimulus_duration
            + self.stimulus_duration
            + self.post_stimulus_duration
        )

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

    @property
    def stimulus_window_ms(self) -> tuple[float, float]:
        """Window in which the stimulus is applied."""
        return (
            self.pre_stimulus_duration,
            self.pre_stimulus_duration + self.stimulus_duration,
        )

    @property
    def step_levels(self) -> tuple[float | None, ...]:
        """The level of each sweep; ``None`` for a waveform without one."""
        return (None,) * self.n_sweeps


@dataclass(frozen=True, eq=False, kw_only=True)
class _SteppedProtocol(ClampProtocol):
    """A family of sweeps, one per level from a minimum to a maximum.

    Attributes:
        min_stimulus: Level of the first sweep.
        max_stimulus: Level of the last sweep; equal to ``min_stimulus`` for a
            single sweep.
        stimulus_step: Spacing between levels; ignored for a single sweep.
    """

    min_stimulus: float
    max_stimulus: float
    stimulus_step: float

    def _validate(self) -> None:
        """Check the shared parameters and the level range."""
        super()._validate()
        self._check_range()

    def _check_range(self) -> None:
        """Check that the levels form a valid range.

        Raises:
            ValueError: If the step is negative, the minimum exceeds the
                maximum, or a range is given with a step of 0.
        """
        if self.stimulus_step < 0.0:
            raise ValueError("stimulus_step must be >= 0.0")
        if self.min_stimulus > self.max_stimulus:
            raise ValueError(
                f"min_stimulus ({self.min_stimulus}) must be"
                f" <= max_stimulus ({self.max_stimulus})"
            )
        if self.min_stimulus != self.max_stimulus and self.stimulus_step == 0.0:
            raise ValueError(
                "stimulus_step must be > 0.0 when min_stimulus != max_stimulus"
            )

    def _levels(self) -> np.ndarray:
        """Return the level of each sweep as an array.

        Returns:
            1-D array of levels, one per sweep.
        """
        return _step_levels(self.min_stimulus, self.max_stimulus, self.stimulus_step)

    @property
    def step_levels(self) -> tuple[float | None, ...]:
        """The level of each sweep."""
        return tuple(float(level) for level in self._levels())


@dataclass(frozen=True, eq=False, kw_only=True)
class _PulseTrainProtocol(ClampProtocol):
    """Pulses repeating from the train start to the end of the sweep.

    ``stimulus_duration`` only sets the sweep length: the pulses do not stop
    at the end of it.

    Attributes:
        pulse_amplitude: Pulse amplitude in µA/cm² or mV.
        pulse_width: Pulse width in ms.
        pulse_interval: Interval between pulse starts in ms.
    """

    pulse_amplitude: float
    pulse_width: float
    pulse_interval: float

    def _validate(self) -> None:
        """Check the shared parameters and the pulse timing.

        Raises:
            ValueError: If the pulse width or interval is not positive, or a
                pulse is not shorter than the pulse interval.
        """
        super()._validate()
        if self.pulse_width <= 0:
            raise ValueError("pulse_width must be positive.")
        if self.pulse_width >= self.pulse_interval:
            raise ValueError(
                f"pulse_width ({self.pulse_width}) must be less than "
                f"pulse_interval ({self.pulse_interval})"
            )

    @property
    def stimulus_window_ms(self) -> tuple[float, float]:
        """From the first pulse to the end of the sweep, where the pulses run."""
        return (self.pre_stimulus_duration, self._sweep_ms)


@dataclass(frozen=True, eq=False, kw_only=True)
class _RampProtocol(ClampProtocol):
    """A linear ramp over the stimulus period."""

    def _validate(self) -> None:
        """Check the shared parameters and that the ramp has a duration.

        Raises:
            ValueError: If the stimulus duration is 0.
        """
        super()._validate()
        if self.stimulus_duration == 0:
            raise ValueError("stimulus_duration must not be zero for a ramp.")


@dataclass(frozen=True, eq=False, kw_only=True)
class _FillingProtocol(ClampProtocol):
    """A waveform that fills the rest of the sweep when its duration is 0."""

    @property
    def stimulus_window_ms(self) -> tuple[float, float]:
        """The stimulus, or from its start to the sweep end when its duration is 0."""
        if self.stimulus_duration == 0.0:
            return (self.pre_stimulus_duration, self._sweep_ms)
        return super().stimulus_window_ms


@dataclass(frozen=True, eq=False, kw_only=True)
class CurrentStepProtocol(_SteppedProtocol):
    """Current steps, one sweep per amplitude.

    Attributes:
        min_stimulus: Step amplitude of the first sweep in µA/cm².
        max_stimulus: Step amplitude of the last sweep in µA/cm².
        stimulus_step: Spacing between amplitudes in µA/cm².
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = "Step"

    def _build_stimulus(self) -> np.ndarray:
        """Build one current step per level.

        Returns:
            Array of shape ``(n_sweeps, n_samples)``.
        """
        return np.array(
            [
                step_current(
                    duration=self._sweep_ms,
                    current_amplitude=float(level),
                    step_start=self.pre_stimulus_duration,
                    step_duration=self.stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                )
                for level in self._levels()
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class CurrentRampProtocol(_RampProtocol):
    """A linear current ramp over the stimulus period.

    Attributes:
        start_current: Current at the start of the ramp in µA/cm².
        end_current: Current at the end of the ramp in µA/cm².
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = "Ramp"

    start_current: float
    end_current: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the ramp.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                ramp_current(
                    duration=self._sweep_ms,
                    start_current=self.start_current,
                    end_current=self.end_current,
                    ramp_start=self.pre_stimulus_duration,
                    ramp_duration=self.stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class CurrentPulseTrainProtocol(_PulseTrainProtocol):
    """A train of current pulses from the end of the pre-stimulus period."""

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = "Pulse Train"

    def _build_stimulus(self) -> np.ndarray:
        """Build the pulse train.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                pulse_train(
                    duration=self._sweep_ms,
                    pulse_amplitude=self.pulse_amplitude,
                    pulse_width=self.pulse_width,
                    pulse_interval=self.pulse_interval,
                    train_start=self.pre_stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class SinusoidalProtocol(_FillingProtocol):
    """A sine-wave current on a DC offset.

    Attributes:
        dc_offset: DC offset in µA/cm².
        amplitude: Sine amplitude in µA/cm².
        frequency: Sine frequency in Hz.
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = "Sinusoidal"

    dc_offset: float
    amplitude: float
    frequency: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the sine wave.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                sinusoidal_current(
                    duration=self._sweep_ms,
                    dc_offset=self.dc_offset,
                    amplitude=self.amplitude,
                    frequency=self.frequency,
                    stimulus_start=self.pre_stimulus_duration,
                    stimulus_duration=self.stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class ChirpProtocol(_FillingProtocol):
    """A current sine whose frequency sweeps linearly, for impedance profiles.

    Attributes:
        dc_offset: DC offset in µA/cm².
        amplitude: Sine amplitude in µA/cm².
        start_frequency: Frequency at the start of the sweep in Hz.
        end_frequency: Frequency at the end of the sweep in Hz.
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = CHIRP_PROTOCOL

    dc_offset: float
    amplitude: float
    start_frequency: float
    end_frequency: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the chirp.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                chirp_current(
                    duration=self._sweep_ms,
                    dc_offset=self.dc_offset,
                    amplitude=self.amplitude,
                    start_frequency=self.start_frequency,
                    end_frequency=self.end_frequency,
                    stimulus_start=self.pre_stimulus_duration,
                    stimulus_duration=self.stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class NoiseProtocol(_FillingProtocol):
    """Gaussian white-noise current.

    Attributes:
        mean_current: Mean current in µA/cm².
        std_current: Standard deviation of the current in µA/cm².
        seed: Seed of the random generator; the same seed gives the same noise.
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = "Noise"

    mean_current: float
    std_current: float
    seed: int

    def _validate(self) -> None:
        """Check the shared parameters and the noise amplitude.

        Raises:
            ValueError: If the standard deviation is negative.
        """
        super()._validate()
        if self.std_current < 0:
            raise ValueError(f"std_current ({self.std_current}) must be >= 0")

    def _build_stimulus(self) -> np.ndarray:
        """Build the noise.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                noise_current(
                    duration=self._sweep_ms,
                    mean_current=self.mean_current,
                    std_current=self.std_current,
                    stimulus_start=self.pre_stimulus_duration,
                    stimulus_duration=self.stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                    seed=self.seed,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class VoltageStepProtocol(_SteppedProtocol):
    """Voltage steps from a holding potential, one sweep per step voltage.

    Attributes:
        holding_voltage: Holding voltage before and after the step in mV.
        min_stimulus: Step voltage of the first sweep in mV.
        max_stimulus: Step voltage of the last sweep in mV.
        stimulus_step: Spacing between step voltages in mV.
    """

    clamp_mode: ClassVar[str] = VOLTAGE_CLAMP
    protocol_type: ClassVar[str] = "Step"

    holding_voltage: float

    def _build_stimulus(self) -> np.ndarray:
        """Build one voltage step per level.

        Returns:
            Array of shape ``(n_sweeps, n_samples)``.
        """
        return np.array(
            [
                step_voltage(
                    duration=self._sweep_ms,
                    voltage_amplitude=float(level),
                    step_start=self.pre_stimulus_duration,
                    step_duration=self.stimulus_duration,
                    holding_voltage=self.holding_voltage,
                    sampling_frequency=self.sampling_frequency,
                )
                for level in self._levels()
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class VoltageRampProtocol(_RampProtocol):
    """A linear voltage ramp from a holding potential, for I-V curves.

    Attributes:
        holding_voltage: Holding voltage before and after the ramp in mV.
        start_voltage: Voltage at the start of the ramp in mV.
        end_voltage: Voltage at the end of the ramp in mV.
    """

    clamp_mode: ClassVar[str] = VOLTAGE_CLAMP
    protocol_type: ClassVar[str] = "Ramp"

    holding_voltage: float
    start_voltage: float
    end_voltage: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the ramp.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                ramp_voltage(
                    duration=self._sweep_ms,
                    start_voltage=self.start_voltage,
                    end_voltage=self.end_voltage,
                    ramp_start=self.pre_stimulus_duration,
                    ramp_duration=self.stimulus_duration,
                    holding_voltage=self.holding_voltage,
                    sampling_frequency=self.sampling_frequency,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class VoltagePulseTrainProtocol(_PulseTrainProtocol):
    """A train of voltage pulses from a holding potential.

    Attributes:
        holding_voltage: Holding voltage between pulses in mV.
    """

    clamp_mode: ClassVar[str] = VOLTAGE_CLAMP
    protocol_type: ClassVar[str] = "Pulse Train"

    holding_voltage: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the pulse train.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                pulse_train_voltage(
                    duration=self._sweep_ms,
                    pulse_amplitude=self.pulse_amplitude,
                    pulse_width=self.pulse_width,
                    pulse_interval=self.pulse_interval,
                    train_start=self.pre_stimulus_duration,
                    holding_voltage=self.holding_voltage,
                    sampling_frequency=self.sampling_frequency,
                )
            ]
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class InactivationProtocol(_SteppedProtocol):
    """Two-pulse steady-state inactivation: a conditioning prepulse, then a test pulse.

    Each sweep holds at a different conditioning prepulse voltage for the
    pre-stimulus period, steps to the fixed test-pulse voltage for the
    stimulus period, then returns to the prepulse level. The test-pulse peak
    current of each sweep against its prepulse voltage gives the h-infinity
    curve. A single sweep has no curve to measure, so a range is required.

    Attributes:
        test_pulse_voltage: Voltage of the test pulse in mV.
        min_stimulus: Most hyperpolarized prepulse voltage in mV.
        max_stimulus: Most depolarized prepulse voltage in mV.
        stimulus_step: Spacing between prepulse voltages in mV.
    """

    clamp_mode: ClassVar[str] = VOLTAGE_CLAMP
    protocol_type: ClassVar[str] = INACTIVATION_PROTOCOL

    test_pulse_voltage: float

    def _check_range(self) -> None:
        """Check that the prepulse voltages form a range of several sweeps.

        Raises:
            ValueError: If the step is not positive, the minimum exceeds the
                maximum, or the minimum equals the maximum.
        """
        if self.stimulus_step < 0.0:
            raise ValueError("stimulus_step must be >= 0.0")
        if self.min_stimulus > self.max_stimulus:
            raise ValueError(
                f"min_stimulus ({self.min_stimulus}) must be"
                f" <= max_stimulus ({self.max_stimulus})"
            )
        if self.min_stimulus == self.max_stimulus:
            raise ValueError(
                "Inactivation protocol requires a conditioning prepulse range "
                "(min_stimulus must differ from max_stimulus)"
            )
        if self.stimulus_step == 0.0:
            raise ValueError(
                "stimulus_step must be > 0.0 for the Inactivation protocol"
            )

    def _build_stimulus(self) -> np.ndarray:
        """Build one sweep per conditioning prepulse voltage.

        Returns:
            Array of shape ``(n_sweeps, n_samples)``.
        """
        return np.array(
            [
                step_voltage(
                    duration=self._sweep_ms,
                    voltage_amplitude=self.test_pulse_voltage,
                    step_start=self.pre_stimulus_duration,
                    step_duration=self.stimulus_duration,
                    holding_voltage=float(prepulse),
                    sampling_frequency=self.sampling_frequency,
                )
                for prepulse in self._levels()
            ]
        )

    @property
    def prepulse_window_ms(self) -> tuple[float, float]:
        """The conditioning prepulse."""
        return (0.0, self.pre_stimulus_duration)

    @property
    def test_window_ms(self) -> tuple[float, float]:
        """The test pulse, which is also the stimulus window."""
        return self.stimulus_window_ms
