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


@dataclass(frozen=True)
class APSweepMetrics:
    """Action-potential measurements of one sweep.

    Attributes:
        sweep_index: Position of the sweep in the run.
        stimulus_ua_per_cm2: Step current of the sweep in µA/cm², or ``None``
            for a waveform without a step level.
        spike_count: Spikes in the whole sweep.
        mean_threshold_mv: Mean voltage in mV at which dV/dt first exceeds
            20 mV/ms.
        mean_peak_mv: Mean peak voltage in mV.
        mean_rise_time_ms: Mean time from threshold to peak in ms.
        mean_half_width_ms: Mean width in ms at half the threshold-to-peak
            amplitude.
        mean_ahp_minimum_mv: Mean lowest voltage in mV after each spike, of
            the spikes followed by a trough; ``None`` when none is.
        mean_isi_ms: Mean inter-spike interval in ms; ``None`` below two
            spikes.
        firing_rate_hz: ``1000 / mean_isi_ms`` in Hz; ``None`` below two
            spikes.
    """

    sweep_index: int
    stimulus_ua_per_cm2: float | None
    spike_count: int
    mean_threshold_mv: float | None
    mean_peak_mv: float | None
    mean_rise_time_ms: float | None
    mean_half_width_ms: float | None
    mean_ahp_minimum_mv: float | None
    mean_isi_ms: float | None
    firing_rate_hz: float | None


@dataclass(frozen=True)
class APMetricsResult:
    """Action-potential shape measured over one sweep or pooled over several.

    Attributes:
        run_id: The run analyzed.
        sweep_indices: The sweeps whose spikes were measured.
        spike_count: Spikes in those sweeps together.
        mean_threshold_mv: Mean threshold voltage in mV over every spike.
        mean_peak_mv: Mean peak voltage in mV over every spike.
        mean_rise_time_ms: Mean threshold-to-peak time in ms over every spike.
        mean_half_width_ms: Mean half-amplitude width in ms over every spike.
        mean_ahp_minimum_mv: Mean lowest voltage in mV after a spike, over the
            spikes followed by a trough; ``None`` when none is.
        mean_isi_ms: Mean inter-spike interval in ms of a single analyzed
            sweep; ``None`` for several sweeps or below two spikes.
        firing_rate_hz: ``1000 / mean_isi_ms`` in Hz, under the same
            conditions as ``mean_isi_ms``.
        per_sweep: The same measurements for each analyzed sweep, when asked
            for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    sweep_indices: tuple[int, ...]
    spike_count: int
    mean_threshold_mv: float | None
    mean_peak_mv: float | None
    mean_rise_time_ms: float | None
    mean_half_width_ms: float | None
    mean_ahp_minimum_mv: float | None
    mean_isi_ms: float | None
    firing_rate_hz: float | None
    per_sweep: tuple[APSweepMetrics, ...] | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class SFASweepMetrics:
    """Spike-frequency adaptation of one sweep.

    Attributes:
        sweep_index: Position of the sweep in the run.
        stimulus_ua_per_cm2: Step current of the sweep in µA/cm², or ``None``.
        spike_count: Spikes in the sweep.
        adaptation_index: ``(f_first - f_last) / f_first``, dimensionless;
            positive when firing slows, negative when it speeds up.
        first_instantaneous_frequency_hz: ``1000 / ISI`` of the first spike
            pair in Hz.
        last_instantaneous_frequency_hz: ``1000 / ISI`` of the last spike pair
            in Hz.
    """

    sweep_index: int
    stimulus_ua_per_cm2: float | None
    spike_count: int
    adaptation_index: float
    first_instantaneous_frequency_hz: float
    last_instantaneous_frequency_hz: float


@dataclass(frozen=True)
class SFAResult:
    """Spike-frequency adaptation of a sweep.

    Attributes:
        run_id: The run analyzed.
        selected: Adaptation of the analyzed sweep.
        instantaneous_frequencies_hz: ``1000 / ISI`` of each spike pair of the
            analyzed sweep in Hz, when asked for; evenly thinned to at most 100
            values.
        per_sweep: Adaptation of every sweep with at least two spikes, when
            asked for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    selected: SFASweepMetrics
    instantaneous_frequencies_hz: tuple[float, ...] | None
    per_sweep: tuple[SFASweepMetrics, ...] | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class BurstSweepMetrics:
    """Bursts of one sweep.

    Attributes:
        sweep_index: Position of the sweep in the run.
        stimulus_ua_per_cm2: Step current of the sweep in µA/cm², or ``None``.
        spike_count: Spikes in the sweep.
        burst_count: Bursts detected.
        unburst_spike_count: Spikes outside any burst.
        burst_start_times_ms: Time of the first spike peak of each burst in ms
            from the start of the sweep, at most 100.
        mean_spikes_per_burst: Mean spikes per burst; ``None`` without bursts.
        mean_intra_burst_frequency_hz: Mean firing rate inside multi-spike
            bursts in Hz; ``None`` without one.
        mean_inter_burst_interval_ms: Mean gap between bursts in ms; ``None``
            below two bursts.
        duty_cycle_fraction: Fraction of the sweep spent inside bursts;
            ``None`` without bursts.
        isi_threshold_ms: Inter-spike interval in ms below which spikes are
            grouped into a burst.
        threshold_method: How that threshold was chosen: ``"user"``,
            ``"auto-histogram"`` or ``"default-fixed"``.
    """

    sweep_index: int
    stimulus_ua_per_cm2: float | None
    spike_count: int
    burst_count: int
    unburst_spike_count: int
    burst_start_times_ms: tuple[float, ...]
    mean_spikes_per_burst: float | None
    mean_intra_burst_frequency_hz: float | None
    mean_inter_burst_interval_ms: float | None
    duty_cycle_fraction: float | None
    isi_threshold_ms: float
    threshold_method: str


@dataclass(frozen=True)
class BurstMetricsResult:
    """Burst firing of a sweep.

    Attributes:
        run_id: The run analyzed.
        selected: Bursts of the analyzed sweep.
        per_sweep: Bursts of every sweep, when asked for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    selected: BurstSweepMetrics
    per_sweep: tuple[BurstSweepMetrics, ...] | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class FIPointResult:
    """Firing during one current step.

    Attributes:
        current_ua_per_cm2: Step current in µA/cm².
        spike_count: Spikes during the step, not counting any before or after.
        mean_firing_rate_hz: ``1000 / mean ISI`` of the spikes during the step
            in Hz; ``None`` below two spikes.
        initial_firing_rate_hz: ``1000 / ISI`` of the first spike pair in Hz;
            ``None`` below two spikes.
        steady_state_firing_rate_hz: ``1000 / ISI`` of the last spike pair in
            Hz; ``None`` below two spikes.
    """

    current_ua_per_cm2: float
    spike_count: int
    mean_firing_rate_hz: float | None
    initial_firing_rate_hz: float | None
    steady_state_firing_rate_hz: float | None


@dataclass(frozen=True)
class FICurveResult:
    """The frequency-current curve of a step family.

    Attributes:
        run_id: The run analyzed.
        stimulus_start_ms: Start of the counting window in ms.
        stimulus_end_ms: End of the counting window in ms.
        rheobase_ua_per_cm2: Smallest step current in µA/cm² that evoked a
            spike, resolved only to the step size; ``None`` when no step did.
        max_mean_firing_rate_hz: Highest mean firing rate in Hz of any step;
            ``None`` when no step fired twice.
        points: One point per step, by increasing current.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    stimulus_start_ms: float
    stimulus_end_ms: float
    rheobase_ua_per_cm2: float | None
    max_mean_firing_rate_hz: float | None
    points: tuple[FIPointResult, ...]
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class PassivePropertiesResult:
    """Passive membrane properties from a subthreshold current step.

    Attributes:
        run_id: The run analyzed.
        method: ``"sweep"`` for a step of the run itself, or
            ``"membrane_test"`` for a separate step on the passive membrane.
        sweep_index: The step analyzed, or ``None`` for a membrane test.
        current_ua_per_cm2: Step current in µA/cm².
        input_resistance_kohm_cm2: Steady-state ΔV / ΔI in kΩ·cm².
        time_constant_ms: Membrane time constant in ms from an exponential fit
            to the start of the response.
        capacitance_uf_per_cm2: ``τ / R_in`` in µF/cm²; ``None`` when R_in is
            zero.
        input_resistance_mohm: Input resistance in MΩ of the cell's membrane
            area; ``None`` when the neuron has no declared area.
        capacitance_pf: Capacitance in pF of the cell's membrane area; ``None``
            when the neuron has no declared area.
        area_cm2: Membrane area in cm² used for the absolute values, or
            ``None``.
        fit_converged: Whether the exponential fit converged; when not, τ is
            estimated from the time to 63 % of the deflection.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    method: str
    sweep_index: int | None
    current_ua_per_cm2: float
    input_resistance_kohm_cm2: float
    time_constant_ms: float
    capacitance_uf_per_cm2: float | None
    input_resistance_mohm: float | None
    capacitance_pf: float | None
    area_cm2: float | None
    fit_converged: bool
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class SagPointResult:
    """Sag and rebound of one hyperpolarizing step.

    Attributes:
        current_ua_per_cm2: Step current in µA/cm², negative.
        peak_voltage_mv: Most negative voltage during the step in mV.
        steady_state_voltage_mv: Mean voltage over the last 15 % of the step
            in mV.
        sag_amplitude_mv: ``steady_state_voltage_mv - peak_voltage_mv`` in mV,
            at least 0; positive when the voltage sags back toward rest.
        rebound_spike_count: Spikes in the rebound window after the step.
    """

    current_ua_per_cm2: float
    peak_voltage_mv: float
    steady_state_voltage_mv: float
    sag_amplitude_mv: float
    rebound_spike_count: int


@dataclass(frozen=True)
class HyperpolarizationResult:
    """Sag during and rebound after hyperpolarizing steps.

    Attributes:
        run_id: The run analyzed.
        sweep_count: Hyperpolarizing steps analyzed.
        largest_sag: The step with the largest sag.
        max_rebound_spike_count: Most rebound spikes after any step.
        current_at_max_rebound_ua_per_cm2: Step current in µA/cm² after which
            the most rebound spikes fired; ``None`` when none fired.
        rebound_window_ms: Time after the step end in ms in which rebound
            spikes are counted.
        per_sweep: Every analyzed step, most negative first, when asked for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    sweep_count: int
    largest_sag: SagPointResult
    max_rebound_spike_count: int
    current_at_max_rebound_ua_per_cm2: float | None
    rebound_window_ms: float
    per_sweep: tuple[SagPointResult, ...] | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class IVPointResult:
    """Current during one voltage step.

    Attributes:
        voltage_mv: Command voltage of the step in mV.
        peak_inward_current_ua_per_cm2: Most negative total current during the
            step in µA/cm².
        peak_outward_current_ua_per_cm2: Most positive total current during
            the step in µA/cm².
        steady_state_current_ua_per_cm2: Mean total current over the last 10 %
            of the step in µA/cm².
    """

    voltage_mv: float
    peak_inward_current_ua_per_cm2: float
    peak_outward_current_ua_per_cm2: float
    steady_state_current_ua_per_cm2: float


@dataclass(frozen=True)
class IVCurveResult:
    """The current-voltage curve of a voltage-step family.

    Attributes:
        run_id: The run analyzed.
        stimulus_start_ms: Start of the measuring window in ms.
        stimulus_end_ms: End of the measuring window in ms.
        largest_inward_current_ua_per_cm2: Most negative peak current of any
            step in µA/cm²; ``None`` when no step drew inward current.
        voltage_at_largest_inward_mv: Step voltage in mV of that current, or
            ``None``.
        points: One point per step, by increasing voltage.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    stimulus_start_ms: float
    stimulus_end_ms: float
    largest_inward_current_ua_per_cm2: float | None
    voltage_at_largest_inward_mv: float | None
    points: tuple[IVPointResult, ...]
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class GVPointResult:
    """Na⁺ conductance at one voltage step.

    Attributes:
        voltage_mv: Command voltage of the step in mV.
        conductance_ms_per_cm2: Chord conductance ``I_peak / (V - E_Na)`` in
            mS/cm².
        g_normalized: Conductance divided by the largest one, dimensionless.
    """

    voltage_mv: float
    conductance_ms_per_cm2: float
    g_normalized: float


@dataclass(frozen=True)
class GVCurveResult:
    """The Na⁺ activation (conductance-voltage) curve of a voltage-step family.

    Attributes:
        run_id: The run analyzed.
        sodium_channel: The Na⁺ channel whose reversal potential is used.
        reversal_potential_mv: That channel's reversal potential in mV.
        max_conductance_ms_per_cm2: Largest chord conductance in mS/cm².
        fit_converged: Whether the Boltzmann fit converged.
        v_half_mv: Half-activation voltage in mV of the fitted
            ``1 / (1 + exp(-(V - v_half) / k))``; ``None`` when the fit did
            not converge.
        slope_factor_mv: Slope factor ``k`` in mV, positive; ``None`` when the
            fit did not converge.
        point_count: Steps used, excluding those within 5 mV of the reversal
            potential or without inward current.
        per_sweep: The conductance at each used step, when asked for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    sodium_channel: str
    reversal_potential_mv: float
    max_conductance_ms_per_cm2: float
    fit_converged: bool
    v_half_mv: float | None
    slope_factor_mv: float | None
    point_count: int
    per_sweep: tuple[GVPointResult, ...] | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class InactivationPointResult:
    """Channel availability after one conditioning prepulse.

    Attributes:
        prepulse_voltage_mv: Conditioning prepulse voltage in mV.
        peak_inward_current_ua_per_cm2: Most negative current during the test
            pulse in µA/cm².
        availability: That current divided by the largest one, dimensionless
            and between 0 and 1.
    """

    prepulse_voltage_mv: float
    peak_inward_current_ua_per_cm2: float
    availability: float


@dataclass(frozen=True)
class InactivationResult:
    """The steady-state inactivation (h∞) curve of a two-pulse protocol.

    Attributes:
        run_id: The run analyzed.
        test_pulse_voltage_mv: Voltage of the test pulse in mV.
        largest_peak_inward_current_ua_per_cm2: Most negative test-pulse
            current of any prepulse in µA/cm².
        fit_converged: Whether the Boltzmann fit converged.
        v_half_mv: Half-inactivation voltage in mV of the fitted
            ``1 / (1 + exp((V - v_half) / k))``; ``None`` when the fit did not
            converge.
        slope_factor_mv: Slope factor ``k`` in mV, positive although the curve
            decreases; ``None`` when the fit did not converge.
        per_sweep: The availability after each prepulse, when asked for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    test_pulse_voltage_mv: float
    largest_peak_inward_current_ua_per_cm2: float
    fit_converged: bool
    v_half_mv: float | None
    slope_factor_mv: float | None
    per_sweep: tuple[InactivationPointResult, ...] | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class ImpedanceSpectrum:
    """Impedance against frequency, thinned to at most 100 frequencies.

    Attributes:
        frequencies_hz: Frequencies in Hz, ascending.
        magnitude_kohm_cm2: ``|Z|`` in kΩ·cm² at each frequency.
        magnitude_mohm: ``|Z|`` in MΩ of the cell's membrane area, or ``None``
            when the neuron has no declared area.
        phase_deg: Phase of Z in degrees; positive when the voltage leads the
            current.
    """

    frequencies_hz: tuple[float, ...]
    magnitude_kohm_cm2: tuple[float, ...]
    magnitude_mohm: tuple[float, ...] | None
    phase_deg: tuple[float, ...]


@dataclass(frozen=True)
class ImpedanceResult:
    """Membrane impedance and subthreshold resonance from a chirp.

    Attributes:
        run_id: The run analyzed.
        has_resonance: Whether ``|Z|`` peaks inside the band, clearly above its
            low-frequency value and with a measurable half-power width.
        resonance_frequency_hz: Frequency of that peak in Hz, or ``None``.
        peak_impedance_kohm_cm2: ``|Z|`` at the peak in kΩ·cm², or ``None``.
        peak_impedance_mohm: The same in MΩ, or ``None`` without a peak or a
            declared membrane area.
        quality_factor: Resonance frequency over the peak's half-power width,
            dimensionless; ``None`` without a peak.
        max_impedance_kohm_cm2: Largest ``|Z|`` in the band in kΩ·cm²; without
            a resonance this is the low-frequency value, near the input
            resistance.
        max_impedance_mohm: The same in MΩ, or ``None`` without a declared
            membrane area.
        band_start_hz: Lowest frequency analyzed in Hz.
        band_end_hz: Highest frequency analyzed in Hz.
        analyzed_window_ms: ``None`` when the whole chirp was analyzed, else
            the length in ms of the spike-free part that was.
        spectrum: The impedance at each frequency, when asked for.
        notes: Caveats that affect how the results read.
        ok: Always ``True``.
    """

    run_id: str
    has_resonance: bool
    resonance_frequency_hz: float | None
    peak_impedance_kohm_cm2: float | None
    peak_impedance_mohm: float | None
    quality_factor: float | None
    max_impedance_kohm_cm2: float
    max_impedance_mohm: float | None
    band_start_hz: float
    band_end_hz: float
    analyzed_window_ms: float | None
    spectrum: ImpedanceSpectrum | None
    notes: tuple[str, ...]
    ok: bool = True


@dataclass(frozen=True)
class TraceSignal:
    """One signal of a trace summary.

    Attributes:
        name: Signal name, such as ``"voltage"`` or a channel current.
        unit: Unit of the values: ``"mV"``, ``"µA/cm²"``, ``"mM"``, or ``"1"``
            for a dimensionless gate.
        values: The signal at each time of the summary, to five significant
            digits.
        window_min: Lowest value over the whole window, from every sample.
        window_max: Highest value over the whole window, from every sample.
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
        start_ms: Start of the window in ms.
        end_ms: End of the window in ms.
        source_sample_count: Samples in the window before thinning.
        source_sample_interval_ms: Interval between samples in ms.
        method: ``"all samples"``, or ``"min-max per bucket"`` when the lowest
            and highest sample of the first signal in each of equal time
            buckets were kept, which keeps spikes that a fixed stride misses.
        time_ms: Time of each kept sample in ms.
        signals: The signals at those times.
        ok: Always ``True``.
    """

    run_id: str
    sweep_index: int
    start_ms: float
    end_ms: float
    source_sample_count: int
    source_sample_interval_ms: float
    method: str
    time_ms: tuple[float, ...]
    signals: tuple[TraceSignal, ...]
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
