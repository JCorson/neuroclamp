"""Records that the agent tools return.

Every record is a frozen dataclass of builtin values, so that
:func:`to_jsonable` converts it directly to JSON.  A numeric field declares its
unit as field metadata, and :func:`to_jsonable` sends the units in a separate
``"units"`` block rather than in the field names.  A record whose units depend
on its values gives them with :class:`_ValueUnits`.  A successful result has
``ok=True``; a :class:`ToolError` has ``ok=False``.
"""

import dataclasses
import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from neuroclamp.analysis import (
    FIAnalysisResult,
    FISlope,
    RheobaseEstimate,
    result_units,
)
from neuroclamp.analysis import to_jsonable as to_jsonable_value
from neuroclamp.analysis import units as u
from neuroclamp.presets import PROTOCOL_PRESETS

from ._parameter_units import override_units, protocol_units, stimulus_unit


class _ValueUnits:
    """Base of a record with units that its field types cannot declare."""

    def value_units(self) -> dict[str, Any]:
        """Return the units that depend on the record's values.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class ToolError:
    """Why a tool call could not be carried out.

    Attributes:
        error: Short code for the kind of failure, such as ``"unknown_preset"``.
        message: What was wrong and, where possible, how to correct it.
        valid_values: The accepted names, when the failure is an unknown name.
        suggested_protocol_presets: Protocol presets that produce a run the
            tool can analyze, when the failure is a run that does not fit.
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
        g_max: Maximal conductance in mS/cm².
        reversal_kind: ``"Nernst"`` with the ion, or ``"GHK"``.
        reversal_potential: Reversal potential in mV.  For a Ca²⁺ channel
            it is the value at the neuron's ``Ca_in``; during a run it follows
            the live intracellular concentration.
        carries_calcium: Whether the channel carries Ca²⁺.
        gating_variables: Names of the channel's gates.
    """

    name: str
    override_key: str
    g_max: float = field(metadata=u.MS_PER_CM2)
    reversal_kind: str
    reversal_potential: float = field(metadata=u.MV)
    carries_calcium: bool
    gating_variables: tuple[str, ...]


@dataclass(frozen=True)
class CalciumDynamicsInfo:
    """The intracellular Ca²⁺ dynamics of a neuron preset.

    Attributes:
        alpha_ca: Conversion from Ca²⁺ current to concentration change in
            mM / (µA/cm² · ms).
        tau_ca: Removal time constant in ms.
        ca_rest: Concentration the pumps and buffers restore, in mM.
    """

    alpha_ca: float = field(metadata=u.MM_PER_UA_PER_CM2_MS)
    tau_ca: float = field(metadata=u.MS)
    ca_rest: float = field(metadata=u.MM)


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
class PresetDetail(_ValueUnits):
    """The biophysical description of a neuron preset.

    Attributes:
        name: Preset name.
        description: What cell the preset models.
        channels: The preset's ion channels.
        capacitance: Membrane capacitance in µF/cm².
        temperature: Temperature in Kelvin.
        q10: Q10 coefficient of the gating kinetics.
        t_ref: Temperature in Kelvin at which the rate constants apply.
        concentrations: Ion concentrations in mM, keyed by parameter name.
        calcium_dynamics: Ca²⁺ dynamics, or ``None``.
        zero_current_potential: Voltage in mV at which the total current is
            zero, or ``None`` when none was found.
        resting_stable: Whether the cell rests there.  ``False`` for a
            pacemaker, which fires without a stimulus.
        start_voltage: Voltage in mV a current-clamp run starts from: the
            zero-current potential when stable, else the preset's ``v_rest``.
        protocol_adjustments: Builder values this neuron changes, keyed by
            protocol-preset name.
        overridable_parameters: Parameters a run can override, keyed by name.
            Each entry names its own unit.
        ok: Always ``True``.
    """

    name: str
    description: str
    channels: tuple[ChannelInfo, ...]
    capacitance: float = field(metadata=u.UF_PER_CM2)
    temperature: float = field(metadata=u.KELVIN)
    q10: float = field(metadata=u.UNITLESS)
    t_ref: float = field(metadata=u.KELVIN)
    concentrations: dict[str, float] = field(metadata=u.MM)
    calcium_dynamics: CalciumDynamicsInfo | None
    zero_current_potential: float | None = field(metadata=u.MV)
    resting_stable: bool
    start_voltage: float = field(metadata=u.MV)
    protocol_adjustments: dict[str, dict[str, float]]
    overridable_parameters: dict[str, ParameterRange]
    ok: bool = True

    def value_units(self) -> dict[str, Any]:
        """Return the units of the protocol adjustments.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        return {
            "protocol_adjustments": {
                name: protocol_units(PROTOCOL_PRESETS[name]["clamp_mode"], values)
                for name, values in self.protocol_adjustments.items()
            }
        }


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
class ProtocolPresetDetail(_ValueUnits):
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

    def value_units(self) -> dict[str, Any]:
        """Return the units of the builder values.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        return {
            "base_params": protocol_units(self.clamp_mode, self.base_params),
            "effective_params": protocol_units(self.clamp_mode, self.effective_params),
        }


@dataclass(frozen=True)
class RunSpec(_ValueUnits):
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
        sampling_frequency: Sampling frequency in Hz.
        initial_voltage: Voltage in mV the run started from.  A
            voltage-clamp sweep starts at its own first command voltage; this
            is that of the first sweep.
        initial_ca_i: Starting intracellular Ca²⁺ in mM for a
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
    sampling_frequency: float = field(metadata=u.HZ)
    initial_voltage: float = field(metadata=u.MV)
    initial_ca_i: float | None = field(metadata=u.MM)
    neuroclamp_version: str

    def value_units(self) -> dict[str, Any]:
        """Return the units of the overrides and builder values.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        return {
            "parameter_overrides": override_units(self.parameter_overrides),
            "protocol_params": protocol_units(self.clamp_mode, self.protocol_params),
        }


@dataclass(frozen=True)
class SweepSummary:
    """The headline measurements of one sweep.

    Attributes:
        index: Position of the sweep in the run, from 0.
        stimulus: Level that distinguishes this sweep of a step family, in
            µA/cm² (current clamp, not counting a holding current) or mV
            (voltage clamp; the conditioning voltage for inactivation).
            ``None`` for other waveforms.
        spike_count: Spikes in the whole current-clamp sweep, including any
            before or after the stimulus; ``None`` in voltage clamp.
        v_min: Lowest membrane voltage in mV.
        v_max: Highest membrane voltage in mV.
        i_total_min: Most negative total ionic current in µA/cm² of a
            voltage-clamp sweep, ``None`` in current clamp.
        i_total_max: Most positive total ionic current in µA/cm² of a
            voltage-clamp sweep, ``None`` in current clamp.
    """

    index: int = field(metadata=u.UNITLESS)
    stimulus: float | None
    spike_count: int | None = field(metadata=u.UNITLESS)
    v_min: float = field(metadata=u.MV)
    v_max: float = field(metadata=u.MV)
    i_total_min: float | None = field(metadata=u.UA_PER_CM2)
    i_total_max: float | None = field(metadata=u.UA_PER_CM2)


@dataclass(frozen=True)
class RunSummary(_ValueUnits):
    """A finished simulation run.

    Attributes:
        run_id: Identifier under which the run is stored.
        sweep_count: Number of sweeps.
        duration: Duration of each sweep in ms.
        sweeps: Per-sweep measurements.
        spec: What was run.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    sweep_count: int = field(metadata=u.UNITLESS)
    duration: float = field(metadata=u.MS)
    sweeps: tuple[SweepSummary, ...]
    spec: RunSpec
    notes: tuple[str, ...]
    ok: bool = True

    def value_units(self) -> dict[str, Any]:
        """Return the units of the sweeps' stimulus levels.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        return {"sweeps": {"stimulus": stimulus_unit(self.spec.clamp_mode)}}


@dataclass(frozen=True)
class TraceSignal:
    """One signal of a trace summary.

    Attributes:
        name: Signal name, such as ``"voltage"`` or a channel current.
        unit: Unit of the values and of the window extremes: ``"mV"``,
            ``"µA/cm²"``, ``"mM"``, or ``""`` for a dimensionless gate.
        values: The signal at each time of the summary, to five significant
            digits.
        window_min: Lowest value over the whole window, from every sample, to
            five significant digits.
        window_max: Highest value over the whole window, from every sample, to
            five significant digits.
    """

    name: str
    unit: str
    values: tuple[float, ...]
    window_min: float
    window_max: float


@dataclass(frozen=True)
class TraceSummary:
    """A thinned view of part of one sweep's traces.

    Attributes:
        run_id: The run.
        sweep_index: The sweep.
        start: Start of the window in ms.
        end: End of the window in ms.
        source_sample_count: Samples in the window before thinning.
        source_sample_interval: Interval between samples in ms.
        method: ``"all samples"``, or ``"min-max per bucket"`` when the lowest
            and highest sample of the first signal in each of equal time
            buckets were kept, which keeps spikes that a fixed stride misses.
        time: Time of each kept sample in ms.
        signals: The signals at those times, each with its own unit.
        ok: Always ``True``.
    """

    run_id: str
    sweep_index: int = field(metadata=u.UNITLESS)
    start: float = field(metadata=u.MS)
    end: float = field(metadata=u.MS)
    source_sample_count: int = field(metadata=u.UNITLESS)
    source_sample_interval: float = field(metadata=u.MS)
    method: str
    time: tuple[float, ...] = field(metadata=u.MS)
    signals: tuple[TraceSignal, ...]
    ok: bool = True


R = TypeVar("R")


@dataclass(frozen=True)
class AnalysisReport(Generic[R]):
    """The result of an analysis tool on a stored run.

    Attributes:
        run_id: ID of the analyzed run.
        result: The library's analysis result for the run.  The units of its
            fields are in the ``"units"`` block of ``to_jsonable``.
        notes: Caveats about the run or the result.
        ok: Always ``True``.
    """

    run_id: str
    result: R
    notes: tuple[str, ...] = ()
    ok: bool = True


@dataclass(frozen=True)
class FICurveReport:
    """The F-I curve of a stored run, its rheobase and its slope.

    Attributes:
        run_id: ID of the analyzed run.
        fi: The F-I curve, one point per sweep.
        rheobase: The rheobase with the steps that bracket it.
        slope: The slope (gain) of the rising part of the curve, or ``None``
            when it has fewer than two different currents.
        notes: Caveats about the run or the result.
        ok: Always ``True``.
    """

    run_id: str
    fi: FIAnalysisResult
    rheobase: RheobaseEstimate
    slope: FISlope | None
    notes: tuple[str, ...] = ()
    ok: bool = True


#: How a measured value compares with a published one.
TargetStatus = Literal[
    "pass",
    "fail",
    "known_deviation",
    "resolved_deviation",
    "undefined",
    "informational",
]


@dataclass(frozen=True)
class Citation:
    """The paper that published measurements come from.

    Attributes:
        citation: Authors, year, journal, volume and first page.
        doi: Digital object identifier.
        preparation: The recorded cells and tissue.
        temperature: Recording temperature.
    """

    citation: str
    doi: str
    preparation: str
    temperature: str


@dataclass(frozen=True)
class KnownDeviation:
    """Why a preset is known to miss a published measurement.

    It describes the unmodified preset. With parameter changes, a value within
    the limit is no worse than recorded, but its cause may be another.

    Attributes:
        reason: What in the preset causes it.
        limit: The value furthest from the accepted range that this explains. A
            neuron beyond it has got worse, and fails.
        issue: URL of the issue that tracks it, or ``None``.
    """

    reason: str
    limit: float
    issue: str | None = None


@dataclass(frozen=True)
class TargetResult:
    """One property of a neuron compared with its published value.

    Attributes:
        metric: What was measured.
        status: How the value compares; see ``check_targets``.
        value: The neuron's value, or ``None`` when it has none.
        low: Lower end of the accepted range, the published mean - 2 SD. An
            informational value is not judged against the range.
        high: Upper end of the accepted range, the published mean + 2 SD.
        published_mean: The published mean.
        published_sd: The published standard deviation between cells.
        cell_count: Number of recorded cells.
        unit: Unit of the value, the range, the mean and the SD.
        undefined_reason: Why there is no value, else ``None``.
        note: What to know when comparing, or ``None``.
        known_deviation: Why the unmodified preset misses the range, when the
            status is ``"known_deviation"``, else ``None``.
    """

    metric: str
    status: TargetStatus
    value: float | None
    low: float
    high: float
    published_mean: float
    published_sd: float
    cell_count: int
    unit: str
    undefined_reason: str | None
    note: str | None
    known_deviation: KnownDeviation | None


@dataclass(frozen=True)
class TargetReport(_ValueUnits):
    """A neuron compared with published recordings of its cell type.

    Attributes:
        neuron_preset: Neuron preset name.
        parameter_overrides: Parameters replaced on the preset.
        source: The paper the published values come from.
        temperature: Temperature in K at which the neuron was simulated: that of
            the recordings, unless ``T`` is overridden.
        results: One comparison per published measurement, each with its unit.
        sweep_count: Sweeps simulated to make the measurements.
        ok: Always ``True``.
    """

    neuron_preset: str
    parameter_overrides: dict[str, float]
    source: Citation
    temperature: float = field(metadata=u.KELVIN)
    results: tuple[TargetResult, ...]
    sweep_count: int = field(metadata=u.UNITLESS)
    ok: bool = True

    def value_units(self) -> dict[str, Any]:
        """Return the units of the overrides.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        return {"parameter_overrides": override_units(self.parameter_overrides)}

    @property
    def regressions(self) -> tuple[TargetResult, ...]:
        """The results that fail or that the neuron has no value for."""
        return tuple(r for r in self.results if r.status in ("fail", "undefined"))


@dataclass(frozen=True)
class AuditReport:
    """The neuron presets compared with their published targets.

    Attributes:
        passed: Whether no checked preset has a regression.
        reports: One report per preset that has targets.
        without_targets: Presets that were not checked, for want of targets.
    """

    passed: bool
    reports: tuple[TargetReport, ...]
    without_targets: tuple[str, ...]


#: Why a fit ended.
FitStopReason = Literal["targets_reached", "converged", "evaluation_limit"]


@dataclass(frozen=True)
class FittedParameter:
    """A parameter that a fit could change.

    Attributes:
        name: Parameter name, as in ``parameter_overrides``.
        start: Value before the fit.
        fitted: Proposed value.
        low: Lowest value the fit could use.
        high: Highest value the fit could use.
        at_bound: Whether the proposed value is within 1% of a bound, so that the
            bound rather than the targets may have set it.
        unit: Unit of the values.
    """

    name: str
    start: float
    fitted: float
    low: float
    high: float
    at_bound: bool
    unit: str


@dataclass(frozen=True)
class FittedMetric:
    """A metric before and after a fit.

    Attributes:
        metric: What was measured.
        fitted: Whether the fit tried to bring it into range.
        before: Value at the start of the fit, with ``start_overrides``, or ``None``.
        after: Value with the proposed parameters, or ``None``.
        low: Lower end of the accepted range.
        high: Upper end of the accepted range.
        in_range: Whether ``after`` is within the range, or ``None`` for a metric
            that depends on cell size and was not fitted, which is not judged.
        unit: Unit of the values.
        undefined_reason: Why ``after`` is ``None``, else ``None``.
        known_deviation: Why the unmodified preset misses the range, if it is known
            to. Parameters that bring the value into range may hide that cause.
    """

    metric: str
    fitted: bool
    before: float | None
    after: float | None
    low: float
    high: float
    in_range: bool | None
    unit: str
    undefined_reason: str | None
    known_deviation: KnownDeviation | None


@dataclass(frozen=True)
class FitReport(_ValueUnits):
    """Parameters proposed to bring a preset into its published ranges.

    Attributes:
        neuron_preset: Neuron preset name.
        parameter_overrides: The proposal, including the overrides the fit started
            from. Pass it to ``check_targets`` or to a run.
        parameters: The fitted parameters with their bounds.
        source: The paper the published values come from.
        temperature: Temperature in K at which the neuron was simulated.
        metrics: Every metric with a target, before and after.
        stop_reason: ``"targets_reached"``, or why the search ended without that:
            ``"converged"`` when it found no better values nearby, or
            ``"evaluation_limit"``.
        evaluations: Parameter sets measured.
        sweep_count: Sweeps simulated to measure them.
        ok: Always ``True``: the search ran. ``stop_reason`` gives its outcome.
    """

    neuron_preset: str
    parameter_overrides: dict[str, float]
    parameters: tuple[FittedParameter, ...]
    source: Citation
    temperature: float = field(metadata=u.KELVIN)
    metrics: tuple[FittedMetric, ...]
    stop_reason: FitStopReason
    evaluations: int = field(metadata=u.UNITLESS)
    sweep_count: int = field(metadata=u.UNITLESS)
    ok: bool = True

    def value_units(self) -> dict[str, Any]:
        """Return the units of the overrides.

        Returns:
            Unit symbols nested like the record's JSON.
        """
        return {"parameter_overrides": override_units(self.parameter_overrides)}


def _without_empty(units: dict[str, Any]) -> dict[str, Any]:
    """Drop the nested blocks that hold no units.

    Args:
        units: A units block from ``result_units``.

    Returns:
        The block without entries that are empty dicts, at any depth.
    """
    pruned: dict[str, Any] = {}
    for key, value in units.items():
        if isinstance(value, dict):
            value = _without_empty(value)
            if not value:
                continue
        pruned[key] = value
    return pruned


@functools.cache
def _declared_units(record_type: type) -> dict[str, Any]:
    """Return the units a record type declares.

    Args:
        record_type: A dataclass type.

    Returns:
        The units block without empty nested blocks.  It is shared between
        calls, so callers must not modify it.
    """
    return _without_empty(result_units(record_type))


def _merged(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Combine two units blocks.

    Args:
        base: A units block.
        extra: A units block whose entries win over those of *base*.

    Returns:
        A new block with the entries of both, merged at every depth.
    """
    merged = dict(base)
    for key, value in extra.items():
        held = merged.get(key)
        both = isinstance(held, dict) and isinstance(value, dict)
        merged[key] = _merged(held, value) if both else value
    return merged


def _held_units(value: Any) -> dict[str, Any]:
    """Return the units block of the record or records a field holds.

    Args:
        value: A field's value.

    Returns:
        The block of a record, the combined block of a list or tuple of
        records, or an empty dict for any other value.
    """
    if isinstance(value, (list, tuple)):
        return functools.reduce(_merged, map(_held_units, value), {})
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _runtime_units(value)
    return {}


def _runtime_units(record: Any) -> dict[str, Any]:
    """Return the units block of a record instance.

    The declared field types give most units.  The values give the rest: the
    record that a field typed with a type variable holds, the keys of a dict
    whose entries share one unit, and the units of :class:`_ValueUnits`.

    Args:
        record: A dataclass instance.

    Returns:
        The units block, nested like the record's JSON.
    """
    units = _declared_units(type(record))
    for field_ in dataclasses.fields(record):
        value = getattr(record, field_.name)
        if "unit" not in field_.metadata:
            units = _merged(units, {field_.name: _held_units(value)})
        elif isinstance(value, Mapping):
            by_key = dict.fromkeys(value, field_.metadata["unit"])
            units = _merged(units, {field_.name: by_key})
    if isinstance(record, _ValueUnits):
        units = _merged(units, record.value_units())
    return _without_empty(units)


def to_jsonable(result: Any) -> dict[str, Any]:
    """Convert a tool result to JSON-compatible builtins with a units block.

    The values come from ``neuroclamp.analysis.to_jsonable``, so NaN and
    infinite floats become ``None``.  A numeric field carries no unit in its
    name; the units are in a top-level ``"units"`` entry that has the same
    keys and nesting as the values, with a unit symbol such as ``"mV"`` or
    ``"mS/cm²"`` for each number (``""`` for a count).  A list of records has
    one block for all its elements, and a dict of numbers has one symbol per
    key.  A record with its own ``unit`` field, such as a
    :class:`ParameterRange`, is left out of the block.  The entry is omitted
    when no number needs it, as for a :class:`ToolError`.

    Args:
        result: One of the records in this module.

    Returns:
        The record as nested dicts and lists, plus ``"units"`` when non-empty.

    Raises:
        TypeError: If the record holds a value with no JSON form.
    """
    converted = to_jsonable_value(result)
    units = _runtime_units(result)
    if units:
        converted["units"] = units
    return converted
