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
from scipy.signal import chirp

from .._sampling import _nearest_sample, _sample_time, _sample_times
from ..constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    INACTIVATION_PROTOCOL,
    NOISE_PROTOCOL,
    PULSE_TRAIN_PROTOCOL,
    RAMP_PROTOCOL,
    SINUSOIDAL_PROTOCOL,
    STEP_PROTOCOL,
    VOLTAGE_CLAMP,
)
from .common import (
    _generate_pulse_train_protocol,
    _generate_ramp_protocol,
    _generate_step_protocol,
    _step_levels,
    _window_mask,
)


@dataclass(frozen=True, eq=False, kw_only=True)
class ClampProtocol(ABC):
    """A built protocol: its parameters, stimulus and the timing to analyze it.

    Every protocol has a pre-stimulus, a stimulus and a post-stimulus period.
    Each subclass adds the parameters of one protocol type and builds the
    stimulus from them on first access. The parameters are checked when the
    record is created, so a record always has a stimulus that can be built.

    Durations are rounded to the nearest sample at the sampling frequency, so
    a duration that is not a whole number of sampling intervals moves the
    stimulus edges by at most half a sample. The windows are ``(start, end)``
    times in ms from the start of the sweep, both ends included: they are the
    times of the first and last samples at the stimulus level, and so members
    of ``time_ms``. They unpack directly into the window arguments of the
    analysis functions.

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
                is shorter than one sampling interval once rounded to the
                nearest sample.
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
        if self._n_samples < 2:
            raise ValueError(
                f"The total sweep duration ({self._sweep_ms} ms) must span at"
                " least one sampling interval"
                f" ({_sample_time(1, self.sampling_frequency)} ms)."
            )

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
    def _n_samples(self) -> int:
        """Number of samples in a sweep: the sweep in whole samples, plus one."""
        return _nearest_sample(self._sweep_ms, self.sampling_frequency) + 1

    def _snap_ms(self, time_ms: float) -> float:
        """Return the time of the sample nearest a time.

        Args:
            time_ms: Time in ms from the start of the sweep.

        Returns:
            Time in ms of the nearest sample, a member of ``time_ms``.
        """
        return _sample_time(
            _nearest_sample(time_ms, self.sampling_frequency),
            self.sampling_frequency,
        )

    @property
    def n_sweeps(self) -> int:
        """Number of sweeps in the protocol."""
        return int(self.stimulus.shape[0])

    @property
    def time_ms(self) -> np.ndarray:
        """Time of each stimulus sample in ms, starting at 0.

        Samples are spaced at exactly the sampling interval. At the
        simulator's sampling frequency this is identical to the ``"time"``
        field of the result simulated from the protocol.
        """
        return _sample_times(self._n_samples, self.sampling_frequency)

    @property
    def duration_ms(self) -> float:
        """Time of the last stimulus sample in ms."""
        return _sample_time(self._n_samples - 1, self.sampling_frequency)

    @property
    def stimulus_window_ms(self) -> tuple[float, float]:
        """Window in which the stimulus is applied."""
        return (
            self._snap_ms(self.pre_stimulus_duration),
            self._snap_ms(self.pre_stimulus_duration + self.stimulus_duration),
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
        return (self._snap_ms(self.pre_stimulus_duration), self.duration_ms)


@dataclass(frozen=True, eq=False, kw_only=True)
class _RampProtocol(ClampProtocol):
    """A linear ramp over the stimulus period."""

    def _validate(self) -> None:
        """Check the shared parameters and that the ramp has a duration.

        Raises:
            ValueError: If the ramp's start and end round to the same sample.
        """
        super()._validate()
        start, end = self.stimulus_window_ms
        if start == end:
            raise ValueError(
                f"stimulus_duration ({self.stimulus_duration} ms) must span at"
                " least one sampling interval"
                f" ({_sample_time(1, self.sampling_frequency)} ms) for a ramp."
            )


@dataclass(frozen=True)
class _StimulusWindow:
    """Where in a sweep a filling waveform runs.

    Attributes:
        mask: Boolean mask of the sweep's samples in the stimulus window.
        onset_s: Time of each of those samples in seconds from the stimulus
            onset sample.
        duration_ms: Time from the first to the last sample of the window in
            ms.
    """

    mask: np.ndarray
    onset_s: np.ndarray
    duration_ms: float


@dataclass(frozen=True, eq=False, kw_only=True)
class _FillingProtocol(ClampProtocol):
    """A waveform that fills the rest of the sweep when its duration is 0."""

    @property
    def stimulus_window_ms(self) -> tuple[float, float]:
        """The stimulus, or from its start to the sweep end when its duration is 0."""
        if self.stimulus_duration == 0.0:
            return (self._snap_ms(self.pre_stimulus_duration), self.duration_ms)
        return super().stimulus_window_ms

    def _filled_window(self) -> _StimulusWindow:
        """Return where in the sweep the waveform runs.

        Returns:
            The stimulus window, which runs to the end of the sweep when the
            stimulus duration is 0.
        """
        start, end = self.stimulus_window_ms
        mask = _window_mask(self._n_samples, start, end, self.sampling_frequency)
        n_window = int(mask.sum())
        return _StimulusWindow(
            mask=mask,
            onset_s=_sample_times(n_window, self.sampling_frequency) / 1000.0,
            duration_ms=_sample_time(n_window - 1, self.sampling_frequency),
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class CurrentStepProtocol(_SteppedProtocol):
    """Current steps, one sweep per amplitude.

    Each step is added to the holding current, so the total current during it
    is ``holding_current`` plus the step amplitude. ``step_levels`` are the
    amplitudes of the steps themselves. This differs from
    :class:`VoltageStepProtocol`, whose levels are absolute voltages.

    Attributes:
        min_stimulus: Step amplitude of the first sweep in µA/cm².
        max_stimulus: Step amplitude of the last sweep in µA/cm².
        stimulus_step: Spacing between amplitudes in µA/cm².
        holding_current: Steady current injected throughout the sweep in
            µA/cm², for example to keep a pacemaking neuron silent.
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = STEP_PROTOCOL

    holding_current: float = 0.0

    def _build_stimulus(self) -> np.ndarray:
        """Build one current step per level, on top of the holding current.

        Returns:
            Array of shape ``(n_sweeps, n_samples)``.
        """
        return np.array(
            [
                _generate_step_protocol(
                    duration=self._sweep_ms,
                    amplitude=self.holding_current + float(level),
                    baseline=self.holding_current,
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
    protocol_type: ClassVar[str] = RAMP_PROTOCOL

    start_current: float
    end_current: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the ramp; the current holds at the start current outside it.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                _generate_ramp_protocol(
                    duration=self._sweep_ms,
                    start_value=self.start_current,
                    end_value=self.end_current,
                    baseline=self.start_current,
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
    protocol_type: ClassVar[str] = PULSE_TRAIN_PROTOCOL

    def _build_stimulus(self) -> np.ndarray:
        """Build the pulse train.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                _generate_pulse_train_protocol(
                    duration=self._sweep_ms,
                    pulse_amplitude=self.pulse_amplitude,
                    pulse_width=self.pulse_width,
                    pulse_interval=self.pulse_interval,
                    baseline=0.0,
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
    protocol_type: ClassVar[str] = SINUSOIDAL_PROTOCOL

    dc_offset: float
    amplitude: float
    frequency: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the sine wave, in sine phase from the stimulus onset.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        window = self._filled_window()
        current = np.zeros(window.mask.size)
        current[window.mask] = self.dc_offset + self.amplitude * np.sin(
            2 * np.pi * self.frequency * window.onset_s
        )
        return current[np.newaxis]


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

    def _validate(self) -> None:
        """Check the shared parameters and that the chirp has a duration.

        A chirp sweeps its frequency over its duration, so it needs at least
        two samples.

        Raises:
            ValueError: If the chirp's start and end round to the same sample.
        """
        super()._validate()
        start, end = self.stimulus_window_ms
        if start == end:
            raise ValueError(
                "The chirp must span at least one sampling interval"
                f" ({_sample_time(1, self.sampling_frequency)} ms)."
            )

    def _build_stimulus(self) -> np.ndarray:
        """Build the chirp, sweeping from the start to the end frequency.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        window = self._filled_window()
        current = np.zeros(window.mask.size)
        # phi=-90 converts scipy's cosine chirp to a sine chirp (sin = cos(x - 90°))
        current[window.mask] = self.dc_offset + self.amplitude * chirp(
            window.onset_s,
            f0=self.start_frequency,
            t1=window.duration_ms / 1000.0,
            f1=self.end_frequency,
            method="linear",
            phi=-90,
        )
        return current[np.newaxis]


@dataclass(frozen=True, eq=False, kw_only=True)
class NoiseProtocol(_FillingProtocol):
    """Gaussian white-noise current.

    Attributes:
        mean_current: Mean current in µA/cm².
        std_current: Standard deviation of the current in µA/cm².
        seed: Seed of the random generator; the same seed gives the same noise.
    """

    clamp_mode: ClassVar[str] = CURRENT_CLAMP
    protocol_type: ClassVar[str] = NOISE_PROTOCOL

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
        """Build the noise from a generator seeded with the record's seed.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        window = self._filled_window()
        current = np.zeros(window.mask.size)
        rng = np.random.default_rng(self.seed)
        current[window.mask] = rng.normal(
            self.mean_current, self.std_current, int(np.sum(window.mask))
        )
        return current[np.newaxis]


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
    protocol_type: ClassVar[str] = STEP_PROTOCOL

    holding_voltage: float

    def _build_stimulus(self) -> np.ndarray:
        """Build one voltage step per level.

        Returns:
            Array of shape ``(n_sweeps, n_samples)``.
        """
        return np.array(
            [
                _generate_step_protocol(
                    duration=self._sweep_ms,
                    amplitude=float(level),
                    baseline=self.holding_voltage,
                    step_start=self.pre_stimulus_duration,
                    step_duration=self.stimulus_duration,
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
    protocol_type: ClassVar[str] = RAMP_PROTOCOL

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
                _generate_ramp_protocol(
                    duration=self._sweep_ms,
                    start_value=self.start_voltage,
                    end_value=self.end_voltage,
                    baseline=self.holding_voltage,
                    ramp_start=self.pre_stimulus_duration,
                    ramp_duration=self.stimulus_duration,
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
    protocol_type: ClassVar[str] = PULSE_TRAIN_PROTOCOL

    holding_voltage: float

    def _build_stimulus(self) -> np.ndarray:
        """Build the pulse train.

        Returns:
            Array of shape ``(1, n_samples)``.
        """
        return np.array(
            [
                _generate_pulse_train_protocol(
                    duration=self._sweep_ms,
                    pulse_amplitude=self.pulse_amplitude,
                    pulse_width=self.pulse_width,
                    pulse_interval=self.pulse_interval,
                    baseline=self.holding_voltage,
                    train_start=self.pre_stimulus_duration,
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
                _generate_step_protocol(
                    duration=self._sweep_ms,
                    amplitude=self.test_pulse_voltage,
                    baseline=float(prepulse),
                    step_start=self.pre_stimulus_duration,
                    step_duration=self.stimulus_duration,
                    sampling_frequency=self.sampling_frequency,
                )
                for prepulse in self._levels()
            ]
        )

    @property
    def prepulse_window_ms(self) -> tuple[float, float]:
        """The conditioning prepulse."""
        return (0.0, self._snap_ms(self.pre_stimulus_duration))

    @property
    def test_window_ms(self) -> tuple[float, float]:
        """The test pulse, which is also the stimulus window."""
        return self.stimulus_window_ms
