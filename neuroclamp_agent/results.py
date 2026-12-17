"""Records that the agent tools return.

Every record is a frozen dataclass of builtin values, with units in the field
names, so that :func:`to_jsonable` converts it directly to JSON.  A successful
result has ``ok=True``; a :class:`ToolError` has ``ok=False``.
"""

import dataclasses
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolError:
    """Why a tool call could not be carried out.

    Attributes:
        error: Short code for the kind of failure, such as ``"unknown_preset"``.
        message: What was wrong and, where possible, how to correct it.
        valid_values: The accepted names, when the failure is an unknown name.
        suggested_protocol_presets: Protocol presets whose run the failed
            analysis accepts, when the failure is a run it cannot analyze.
        ok: Always ``False``.
    """

    error: str
    message: str
    valid_values: tuple[str, ...] = ()
    suggested_protocol_presets: tuple[str, ...] = ()
    ok: bool = False


@dataclass(frozen=True)
class PresetInfo:
    """A neuron preset's name and one-line description.

    Attributes:
        name: Key that selects the preset.
        description: What cell the preset models.
    """

    name: str
    description: str


@dataclass(frozen=True)
class PresetList:
    """The available neuron presets.

    Attributes:
        presets: One entry per preset.
        ok: Always ``True``.
    """

    presets: tuple[PresetInfo, ...]
    ok: bool = True


@dataclass(frozen=True)
class ChannelInfo:
    """One ion channel of a neuron preset.

    Attributes:
        name: Channel name.
        override_key: Parameter name that overrides the maximal conductance.
        g_max_ms_per_cm2: Maximal conductance in mS/cm².
        reversal_kind: ``"Nernst"`` with the ion, or ``"GHK"``.
        reversal_potential_mv: Reversal potential in mV.  For a Ca²⁺ channel
            it is the value at the neuron's ``Ca_in``; during a run it follows
            the live intracellular concentration.
        carries_calcium: Whether the channel carries Ca²⁺.
        gating_variables: Names of the channel's gates.
    """

    name: str
    override_key: str
    g_max_ms_per_cm2: float
    reversal_kind: str
    reversal_potential_mv: float
    carries_calcium: bool
    gating_variables: tuple[str, ...]


@dataclass(frozen=True)
class CalciumDynamicsInfo:
    """The intracellular Ca²⁺ dynamics of a neuron preset.

    Attributes:
        alpha_ca: Conversion from Ca²⁺ current to concentration change in
            mM / (µA/cm² · ms).
        tau_ca_ms: Removal time constant in ms.
        ca_rest_mm: Concentration the pumps and buffers restore, in mM.
    """

    alpha_ca: float
    tau_ca_ms: float
    ca_rest_mm: float


@dataclass(frozen=True)
class ParameterRange:
    """A parameter a run can override.

    Attributes:
        value: The preset's value.
        min: Smallest accepted override.
        max: Largest accepted override.
        unit: Unit of the value and the bounds.
    """

    value: float
    min: float
    max: float
    unit: str


@dataclass(frozen=True)
class PresetDetail:
    """The biophysical description of a neuron preset.

    Attributes:
        name: Preset name.
        description: What cell the preset models.
        channels: The preset's ion channels.
        capacitance_uf_per_cm2: Membrane capacitance in µF/cm².
        temperature_k: Temperature in Kelvin.
        q10: Q10 coefficient of the gating kinetics.
        t_ref_k: Temperature in Kelvin at which the rate constants apply.
        concentrations_mm: Ion concentrations in mM, keyed by parameter name.
        calcium_dynamics: Ca²⁺ dynamics, or ``None``.
        zero_current_potential_mv: Voltage in mV at which the total current is
            zero, or ``None`` when none was found.
        resting_stable: Whether the cell rests there.  ``False`` for a
            pacemaker, which fires without a stimulus.
        start_voltage_mv: Voltage in mV a current-clamp run starts from: the
            zero-current potential when stable, else the preset's ``v_rest``.
        protocol_adjustments: Builder values this neuron changes, keyed by
            protocol-preset name.
        overridable_parameters: Parameters a run can override, keyed by name.
        ok: Always ``True``.
    """

    name: str
    description: str
    channels: tuple[ChannelInfo, ...]
    capacitance_uf_per_cm2: float
    temperature_k: float
    q10: float
    t_ref_k: float
    concentrations_mm: dict[str, float]
    calcium_dynamics: CalciumDynamicsInfo | None
    zero_current_potential_mv: float | None
    resting_stable: bool
    start_voltage_mv: float
    protocol_adjustments: dict[str, dict[str, float]]
    overridable_parameters: dict[str, ParameterRange]
    ok: bool = True


@dataclass(frozen=True)
class ProtocolPresetInfo:
    """A protocol preset's name, mode and one-line description.

    Attributes:
        name: Key that selects the protocol preset.
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        protocol_type: Waveform type, such as ``"Step"``.
        description: What the protocol measures.
    """

    name: str
    clamp_mode: str
    protocol_type: str
    description: str


@dataclass(frozen=True)
class ProtocolPresetList:
    """The available protocol presets.

    Attributes:
        protocols: One entry per protocol preset.
        ok: Always ``True``.
    """

    protocols: tuple[ProtocolPresetInfo, ...]
    ok: bool = True


@dataclass(frozen=True)
class ProtocolPresetDetail:
    """A protocol preset, optionally as adjusted for one neuron.

    Attributes:
        name: Protocol-preset name.
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        protocol_type: Waveform type.
        description: What the protocol measures.
        base_params: Builder values of the preset itself.
        neuron_preset: Neuron the values are adjusted for, or ``None``.
        effective_params: Builder values a run uses before any override.
        blocked_channels: Channels of that neuron the protocol sets to zero
            conductance.  ``None`` when the protocol blocks channels but no
            neuron was given to name them.
        ok: Always ``True``.
    """

    name: str
    clamp_mode: str
    protocol_type: str
    description: str
    base_params: dict[str, float]
    neuron_preset: str | None
    effective_params: dict[str, float]
    blocked_channels: tuple[str, ...] | None
    ok: bool = True


@dataclass(frozen=True)
class RunSpec:
    """Everything needed to reproduce a run.

    Attributes:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        neuron_preset: Neuron preset name.
        parameter_overrides: Parameters replaced on the preset.
        protocol_preset: Protocol preset name, or ``None``.
        protocol_type: Waveform type.
        protocol_params: Every builder value used.  Those the waveform type
            does not use have no effect.
        blocked_channels: Channels the protocol preset set to zero.
        noise_seed: Seed of a Noise protocol, or ``None``.
        sampling_frequency_hz: Sampling frequency in Hz.
        initial_voltage_mv: Voltage in mV the run started from.  A
            voltage-clamp sweep starts at its own first command voltage; this
            is that of the first sweep.
        initial_ca_i_mm: Starting intracellular Ca²⁺ in mM for a
            current-clamp run of a neuron with Ca²⁺ dynamics, else ``None``.
        neuroclamp_version: Version of the simulator.
    """

    clamp_mode: str
    neuron_preset: str
    parameter_overrides: dict[str, float]
    protocol_preset: str | None
    protocol_type: str
    protocol_params: dict[str, float]
    blocked_channels: tuple[str, ...]
    noise_seed: int | None
    sampling_frequency_hz: float
    initial_voltage_mv: float
    initial_ca_i_mm: float | None
    neuroclamp_version: str


@dataclass(frozen=True)
class SweepSummary:
    """The headline measurements of one sweep.

    Attributes:
        index: Position of the sweep in the run, from 0.
        stimulus: Level that distinguishes this sweep of a step family, in
            µA/cm² (current clamp) or mV (voltage clamp; the conditioning
            voltage for inactivation).  ``None`` for other waveforms.
        spike_count: Spikes in the whole current-clamp sweep, including any
            before or after the stimulus; ``None`` in voltage clamp.
        v_min_mv: Lowest membrane voltage in mV.
        v_max_mv: Highest membrane voltage in mV.
        i_total_min_ua_per_cm2: Most negative total ionic current in µA/cm² of a
            voltage-clamp sweep, ``None`` in current clamp.
        i_total_max_ua_per_cm2: Most positive total ionic current in µA/cm² of a
            voltage-clamp sweep, ``None`` in current clamp.
    """

    index: int
    stimulus: float | None
    spike_count: int | None
    v_min_mv: float
    v_max_mv: float
    i_total_min_ua_per_cm2: float | None
    i_total_max_ua_per_cm2: float | None


@dataclass(frozen=True)
class RunSummary:
    """A finished simulation run.

    Attributes:
        run_id: Identifier under which the run is stored.
        sweep_count: Number of sweeps.
        duration_ms: Duration of each sweep in ms.
        sweeps: Per-sweep measurements.
        spec: What was run.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    sweep_count: int
    duration_ms: float
    sweeps: tuple[SweepSummary, ...]
    spec: RunSpec
    notes: tuple[str, ...]
    ok: bool = True


def to_jsonable(result: Any) -> dict[str, Any]:
    """Convert a tool result to JSON-compatible builtins.

    Args:
        result: One of the records in this module.

    Returns:
        The record as nested dicts and lists.

    Raises:
        TypeError: If the record holds a value JSON cannot represent.
        ValueError: If the record holds NaN or an infinity.
    """
    return json.loads(json.dumps(dataclasses.asdict(result), allow_nan=False))
