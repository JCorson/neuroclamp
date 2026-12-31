"""Tools that run current-clamp and voltage-clamp simulations.

A run reproduces what the web app does: the protocol preset is merged with the
neuron's adjustments, channels the preset blocks are set to zero, and a
current-clamp run starts at the cell's resting state.
"""

import dataclasses
import inspect
import random
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

import numpy as np

from neuroclamp import (
    ClampRun,
    ClampState,
    CurrentStepProtocol,
    SimulationResult,
    analyze_aps_from_result,
    find_starting_point,
    simulate_current_clamp,
    simulate_voltage_clamp,
    starting_state,
)
from neuroclamp.constants import (
    CURRENT_CLAMP,
    NOISE_PROTOCOL,
    SIM_SAMPLING_FREQ,
    STEP_PROTOCOL,
    VOLTAGE_CLAMP,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import (
    NEURON_PRESETS,
    PROTOCOL_CHANNEL_BLOCKS,
    PROTOCOL_PRESETS,
    resolve_protocol_preset,
)
from neuroclamp.protocols import ClampProtocol
from neuroclamp.protocols.builders import (
    build_current_protocol,
    build_voltage_protocol,
)

from .._limits import VOLTAGE_BOUND_MV, check_protocol, reaches_voltage_bound
from .._overrides import apply_overrides
from ..registry import RunRecord, default_registry
from ..results import RunSpec, RunSummary, SweepSummary, ToolError
from .neuron import unknown_preset
from .protocols import unknown_protocol_preset

CurrentProtocolType = Literal[
    "Step", "Ramp", "Pulse Train", "Sinusoidal", "Chirp", "Noise"
]
VoltageProtocolType = Literal["Step", "Ramp", "Pulse Train", "Inactivation"]

_BUILDERS: dict[str, Callable[..., ClampProtocol]] = {
    CURRENT_CLAMP: build_current_protocol,
    VOLTAGE_CLAMP: build_voltage_protocol,
}
_TOOL_NAMES = {CURRENT_CLAMP: "run_current_clamp", VOLTAGE_CLAMP: "run_voltage_clamp"}


def _simulator_version() -> str:
    """Return the installed neuroclamp version.

    Returns:
        The version, or ``"0+unknown"`` when the package is imported from a
        source tree without being installed.
    """
    try:
        return version("neuroclamp")
    except PackageNotFoundError:
        return "0+unknown"


def _builder_defaults(clamp_mode: str) -> dict[str, float]:
    """Return the default of every numeric argument of a protocol builder.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.

    Returns:
        Argument names and defaults, without the sampling frequency, which
        the simulator fixes, or the noise seed.
    """
    parameters = inspect.signature(_BUILDERS[clamp_mode]).parameters.values()
    return {
        p.name: float(p.default)
        for p in parameters
        if p.default is not inspect.Parameter.empty
        and p.name not in ("sampling_frequency", "seed")
    }


def _simulate(
    neuron: Neuron, protocol: ClampProtocol, initial_state: ClampState | None
) -> SimulationResult:
    """Run every sweep of a protocol.

    Args:
        neuron: The neuron to simulate.
        protocol: The protocol whose stimulus is simulated.
        initial_state: State every sweep starts from, or ``None`` for the clamp
            mode's default.

    Returns:
        One result per sweep, of shape ``(n_sweeps, n_samples)``.
    """
    current = protocol.clamp_mode == CURRENT_CLAMP
    simulate = simulate_current_clamp if current else simulate_voltage_clamp
    return simulate(neuron, protocol.stimulus, initial_state=initial_state)


def _summarize_sweep(
    clamp_mode: str, index: int, level: float | None, result: SimulationResult
) -> SweepSummary:
    """Reduce one sweep to its headline measurements.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        index: Position of the sweep.
        level: Step level that distinguishes the sweep, if any.
        result: The simulated sweep.

    Returns:
        The summary.
    """
    current = clamp_mode == CURRENT_CLAMP
    voltage = result["voltage"]
    return SweepSummary(
        index=index,
        stimulus=level,
        spike_count=analyze_aps_from_result(result).spike_count if current else None,
        v_min=float(voltage.min()),
        v_max=float(voltage.max()),
        i_total_min=None if current else float(result["Itotal"].min()),
        i_total_max=None if current else float(result["Itotal"].max()),
    )


def _check_types(
    neuron_preset: object,
    protocol_preset: object,
    protocol_type: object,
    arguments: Mapping[str, object],
    noise_seed: object,
    parameter_overrides: object,
) -> ToolError | None:
    """Check that the arguments of a run tool have the declared types.

    A caller that does not enforce the type hints can send anything, and the
    tools answer with an error record instead of raising.

    Args:
        neuron_preset: Neuron preset name.
        protocol_preset: Protocol preset name, or ``None``.
        protocol_type: Waveform type, or ``None``.
        arguments: Builder arguments of the tool; ``None`` means not given.
        noise_seed: Seed of a Noise protocol, or ``None``.
        parameter_overrides: Neuron parameters to replace, or ``None``.

    Returns:
        ``None`` when the types are right, otherwise the error.
    """
    problem = None
    if not isinstance(neuron_preset, str):
        problem = "neuron_preset must be a string."
    elif not isinstance(protocol_preset, str | None):
        problem = "protocol_preset must be a string."
    elif not isinstance(protocol_type, str | None):
        problem = "protocol_type must be a string."
    elif any(
        value is not None
        and (isinstance(value, bool) or not isinstance(value, int | float))
        for value in arguments.values()
    ):
        problem = "Protocol values must be numbers."
    elif noise_seed is not None and (
        isinstance(noise_seed, bool) or not isinstance(noise_seed, int)
    ):
        problem = "noise_seed must be an integer."
    elif parameter_overrides is not None and not (
        isinstance(parameter_overrides, Mapping)
        and all(isinstance(name, str) for name in parameter_overrides)
    ):
        problem = "parameter_overrides must map parameter names to numbers."
    return None if problem is None else ToolError("invalid_argument", problem)


def _run(
    clamp_mode: str,
    neuron_preset: str,
    protocol_preset: str | None,
    protocol_type: str | None,
    arguments: Mapping[str, float | None],
    noise_seed: int | None,
    parameter_overrides: Mapping[str, float] | None,
) -> RunSummary | ToolError:
    """Resolve, validate, simulate and store one run.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        neuron_preset: Neuron preset name.
        protocol_preset: Protocol preset name, or ``None``.
        protocol_type: Waveform type, or ``None`` for the preset's or "Step".
        arguments: Builder arguments of the tool; ``None`` means not given.
        noise_seed: Seed of a Noise protocol.
        parameter_overrides: Neuron parameters to replace.

    Returns:
        The run summary, or why the run could not be carried out.
    """
    error = _check_types(
        neuron_preset,
        protocol_preset,
        protocol_type,
        arguments,
        noise_seed,
        parameter_overrides,
    )
    if error is not None:
        return error
    if neuron_preset not in NEURON_PRESETS:
        return unknown_preset(neuron_preset)

    given = {name: value for name, value in arguments.items() if value is not None}
    if protocol_preset is None:
        config: dict[str, object] = dict(given)
    else:
        if protocol_preset not in PROTOCOL_PRESETS:
            return unknown_protocol_preset(protocol_preset)
        config = resolve_protocol_preset(protocol_preset, neuron_preset, **given)
        mode = config.pop("clamp_mode")
        if mode != clamp_mode:
            return ToolError(
                "wrong_clamp_mode",
                f"{protocol_preset!r} is a {mode} protocol; "
                f"use {_TOOL_NAMES[str(mode)]}.",
            )
        preset_type = str(config.pop("protocol_type"))
        if protocol_type not in (None, preset_type):
            return ToolError(
                "invalid_protocol",
                f"{protocol_preset!r} is a {preset_type} protocol, not "
                f"{protocol_type}.  Leave out protocol_type or protocol_preset.",
            )
        protocol_type = preset_type
    protocol_type = protocol_type or STEP_PROTOCOL

    params = _builder_defaults(clamp_mode)
    params.update(
        {
            name: float(value)
            for name, value in config.items()
            if isinstance(value, (int, float))
        }
    )
    error = check_protocol(clamp_mode, protocol_type, params)
    if error is not None:
        return error

    if noise_seed is not None and protocol_type != NOISE_PROTOCOL:
        return ToolError(
            "invalid_protocol", f"noise_seed has no effect on a {protocol_type}."
        )
    noise: dict[str, int] = {}
    if protocol_type == NOISE_PROTOCOL:
        if noise_seed is not None and noise_seed < 0:
            return ToolError("out_of_range", "noise_seed must not be negative.")
        noise["seed"] = random.randrange(2**31) if noise_seed is None else noise_seed
    try:
        protocol = _BUILDERS[clamp_mode](
            protocol_type=protocol_type,
            sampling_frequency=SIM_SAMPLING_FREQ,
            **params,
            **noise,
        )
    except (TypeError, ValueError) as exc:
        return ToolError("invalid_protocol", str(exc))

    neuron = NEURON_PRESETS[neuron_preset]()
    block = PROTOCOL_CHANNEL_BLOCKS.get(protocol_preset or "")
    blocked = () if block is None else block(neuron)
    neuron = dataclasses.replace(
        neuron,
        channels=tuple(
            dataclasses.replace(ch, g_max=0.0) if ch.name in blocked else ch
            for ch in neuron.channels
        ),
    )
    overrides = dict(parameter_overrides or {})
    configured = apply_overrides(neuron, overrides)
    if isinstance(configured, ToolError):
        return configured
    neuron = configured
    # An override replaces the block, so that channel is not blocked in the run.
    blocked = tuple(name for name in blocked if f"g_{name}" not in overrides)

    notes: list[str] = []
    initial_state = None
    if clamp_mode == CURRENT_CLAMP:
        hold = (
            protocol.holding_current
            if isinstance(protocol, CurrentStepProtocol)
            else 0.0
        )
        if not find_starting_point(neuron, hold).stable:
            held = f" at a holding current of {hold:g} µA/cm²" if hold else ""
            notes.append(
                f"The run started from {neuron.v_rest:g} mV, because no stable "
                f"resting potential{held} was found that this neuron reaches "
                "without firing. It may fire or drift without a stimulus."
            )
        initial_state = starting_state(neuron, hold)

    try:
        results = _simulate(neuron, protocol, initial_state)
    except (TypeError, ValueError) as exc:
        return ToolError("simulation_failed", str(exc))
    run = ClampRun(
        neuron=neuron, protocol=protocol, results=results, initial_state=initial_state
    )

    if clamp_mode == CURRENT_CLAMP and reaches_voltage_bound(run.results["voltage"]):
        return ToolError(
            "simulation_unstable",
            f"The membrane voltage reached the simulator's ±{VOLTAGE_BOUND_MV:g} mV "
            "limit, so the trace and any spikes in it are not physiological. "
            "Inject less current, or override conductances and capacitance less.",
        )

    if clamp_mode == VOLTAGE_CLAMP and not np.all(np.isfinite(run.results["Itotal"])):
        return ToolError(
            "simulation_failed",
            "The total ionic current is not finite, so the run has no usable "
            "result. Override conductances and concentrations less, or use a "
            "narrower range of command voltages.",
        )

    registry = default_registry()
    summary = RunSummary(
        run_id=registry.new_run_id(),
        sweep_count=run.protocol.n_sweeps,
        duration=params["pre_stimulus_duration"]
        + params["stimulus_duration"]
        + params["post_stimulus_duration"],
        sweeps=tuple(
            _summarize_sweep(clamp_mode, index, level, result)
            for index, (level, result) in enumerate(
                zip(run.protocol.step_levels, run.results, strict=True)
            )
        ),
        spec=RunSpec(
            clamp_mode=clamp_mode,
            neuron_preset=neuron_preset,
            parameter_overrides={k: float(v) for k, v in overrides.items()},
            protocol_preset=protocol_preset,
            protocol_type=protocol_type,
            protocol_params=params,
            blocked_channels=blocked,
            noise_seed=noise.get("seed"),
            sampling_frequency=float(SIM_SAMPLING_FREQ),
            initial_voltage=float(
                run.protocol.stimulus[0, 0]
                if initial_state is None
                else initial_state.V
            ),
            initial_ca_i=None
            if initial_state is None or neuron.calcium_dynamics is None
            else initial_state.ca_i,
            neuroclamp_version=_simulator_version(),
        ),
        notes=tuple(notes),
    )
    registry.add(RunRecord(run, summary))
    return summary


def run_current_clamp(
    neuron_preset: str,
    protocol_preset: str | None = None,
    protocol_type: CurrentProtocolType | None = None,
    pre_stimulus_duration: float | None = None,
    stimulus_duration: float | None = None,
    post_stimulus_duration: float | None = None,
    min_stimulus: float | None = None,
    max_stimulus: float | None = None,
    stimulus_step: float | None = None,
    start_current: float | None = None,
    end_current: float | None = None,
    pulse_amplitude: float | None = None,
    pulse_width: float | None = None,
    pulse_interval: float | None = None,
    dc_offset: float | None = None,
    amplitude: float | None = None,
    frequency: float | None = None,
    start_frequency: float | None = None,
    end_frequency: float | None = None,
    mean_current: float | None = None,
    std_current: float | None = None,
    holding_current: float | None = None,
    noise_seed: int | None = None,
    parameter_overrides: dict[str, float] | None = None,
) -> RunSummary | ToolError:
    """Inject current into a neuron and record its membrane voltage.

    Give a protocol preset, a waveform type with its values, or both: values
    given here replace the preset's.  Values left out come from the preset,
    including the neuron's adjustments to it, or else from the defaults of
    :func:`neuroclamp.build_current_protocol`.

    A sweep lasts at most 10 s, and a run at most 64 sweeps and 60 s in all.
    Currents are limited to ±1000 µA/cm², and a run whose voltage reaches
    ±150 mV is rejected as unphysiological.

    Args:
        neuron_preset: Neuron preset name, as returned by ``list_presets``.
        protocol_preset: Current-clamp protocol preset name.
        protocol_type: Waveform type, "Step" when there is no preset.
        pre_stimulus_duration: Time before the stimulus in ms.
        stimulus_duration: Stimulus time in ms.
        post_stimulus_duration: Time after the stimulus in ms.
        min_stimulus: Step current in µA/cm², or the lowest of a family.
        max_stimulus: Highest step current of a family in µA/cm².
        stimulus_step: Increment between sweeps of a family in µA/cm².
        start_current: Ramp start in µA/cm².
        end_current: Ramp end in µA/cm².
        pulse_amplitude: Pulse train amplitude in µA/cm².
        pulse_width: Pulse width in ms.
        pulse_interval: Time between pulse starts in ms.
        dc_offset: Offset of a sinusoid or chirp in µA/cm².
        amplitude: Amplitude of a sinusoid or chirp in µA/cm².
        frequency: Sinusoid frequency in Hz.
        start_frequency: Chirp start frequency in Hz.
        end_frequency: Chirp end frequency in Hz.
        mean_current: Noise mean in µA/cm².
        std_current: Noise standard deviation in µA/cm².
        holding_current: Steady current in µA/cm² throughout a Step protocol, 0
            when left out.  Each step is added to it, and the analyses report
            currents relative to it.  A negative one can silence a neuron that
            fires on its own; the run then starts from the held resting state.
        noise_seed: Seed of a Noise protocol; drawn and recorded when left out.
        parameter_overrides: Neuron parameters to replace, keyed as in the
            ``overridable_parameters`` of ``describe_preset``.

    Returns:
        A run ID with each sweep's spike count and voltage range, never the
        traces; or an error saying what to correct.
    """
    arguments = {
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
        "holding_current": holding_current,
    }
    return _run(
        CURRENT_CLAMP,
        neuron_preset,
        protocol_preset,
        protocol_type,
        arguments,
        noise_seed,
        parameter_overrides,
    )


def run_voltage_clamp(
    neuron_preset: str,
    protocol_preset: str | None = None,
    protocol_type: VoltageProtocolType | None = None,
    pre_stimulus_duration: float | None = None,
    stimulus_duration: float | None = None,
    post_stimulus_duration: float | None = None,
    holding_voltage: float | None = None,
    min_stimulus: float | None = None,
    max_stimulus: float | None = None,
    stimulus_step: float | None = None,
    start_voltage: float | None = None,
    end_voltage: float | None = None,
    pulse_amplitude: float | None = None,
    pulse_width: float | None = None,
    pulse_interval: float | None = None,
    test_pulse_voltage: float | None = None,
    parameter_overrides: dict[str, float] | None = None,
) -> RunSummary | ToolError:
    """Command a neuron's membrane voltage and record its ionic current.

    Give a protocol preset, a waveform type with its values, or both: values
    given here replace the preset's.  Values left out come from the preset,
    including the neuron's adjustments to it, or else from the defaults of
    :func:`neuroclamp.build_voltage_protocol`.  The "Na+ Channel Activation"
    preset also blocks every channel that does not carry Na⁺.

    A sweep lasts at most 10 s, and a run at most 64 sweeps and 60 s in all.
    Command voltages are limited to ±200 mV.

    Args:
        neuron_preset: Neuron preset name, as returned by ``list_presets``.
        protocol_preset: Voltage-clamp protocol preset name.
        protocol_type: Waveform type, "Step" when there is no preset.
        pre_stimulus_duration: Time before the stimulus in ms; the
            conditioning prepulse of an inactivation protocol.
        stimulus_duration: Stimulus time in ms; the test pulse of an
            inactivation protocol.
        post_stimulus_duration: Time after the stimulus in ms.
        holding_voltage: Holding voltage in mV.
        min_stimulus: Step voltage in mV, or the lowest of a family.
        max_stimulus: Highest step voltage of a family in mV.
        stimulus_step: Increment between sweeps of a family in mV.
        start_voltage: Ramp start in mV.
        end_voltage: Ramp end in mV.
        pulse_amplitude: Pulse train amplitude in mV.
        pulse_width: Pulse width in ms.
        pulse_interval: Time between pulse starts in ms.
        test_pulse_voltage: Test-pulse voltage of an inactivation protocol in mV.
        parameter_overrides: Neuron parameters to replace, keyed as in the
            ``overridable_parameters`` of ``describe_preset``.

    Returns:
        A run ID with each sweep's voltage and total-current range, never the
        traces; or an error saying what to correct.
    """
    arguments = {
        "pre_stimulus_duration": pre_stimulus_duration,
        "stimulus_duration": stimulus_duration,
        "post_stimulus_duration": post_stimulus_duration,
        "holding_voltage": holding_voltage,
        "min_stimulus": min_stimulus,
        "max_stimulus": max_stimulus,
        "stimulus_step": stimulus_step,
        "start_voltage": start_voltage,
        "end_voltage": end_voltage,
        "pulse_amplitude": pulse_amplitude,
        "pulse_width": pulse_width,
        "pulse_interval": pulse_interval,
        "test_pulse_voltage": test_pulse_voltage,
    }
    return _run(
        VOLTAGE_CLAMP,
        neuron_preset,
        protocol_preset,
        protocol_type,
        arguments,
        None,
        parameter_overrides,
    )
