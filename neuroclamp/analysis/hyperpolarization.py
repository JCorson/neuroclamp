"""Sag and rebound analysis for hyperpolarization multi-sweep simulations.

Provides functions to measure voltage sag (Ih-driven depolarizing drift during a
negative current step) and count rebound spikes at step offset from each sweep of
a multi-sweep current-clamp experiment.

Voltage sag is driven by Ih (HCN channels) and is present only in neurons that
express those channels (cortical pyramidal, thalamic relay, CA1, STN, dopaminergic).

Rebound spikes arise from several distinct biophysical mechanisms depending on the
neuron model:

- **ICaT de-inactivation** (thalamic relay, TRN, STN, Purkinje): sustained
  hyperpolarization removes T-type Ca²⁺ channel inactivation; on release the
  low-threshold ICaT activates and drives a post-inhibitory burst.
- **Ih-driven overshoot** (dopaminergic, cortical pyramidal): Ih activated during
  the step continues to conduct after release, transiently depolarizing the
  membrane above threshold in high-excitability cells.
- **HH anode-break excitation** (squid giant axon, cortical pyramidal): deep
  hyperpolarization fully de-inactivates the Na⁺ h-gate and deactivates the K⁺
  n-gate; on release m activates before h re-inactivates, triggering an action
  potential (Hodgkin & Huxley, 1952).

``rebound_spike_count`` is a mechanism-agnostic counter — it records spikes that
fall within ``rebound_window_ms`` of step offset regardless of which of the above
mechanisms produced them.

Data classes:
    SagPoint: Per-step sag and rebound measurement record.
    HyperpolarizationAnalysisResult: Aggregated analysis output.
"""

import dataclasses

import numpy as np

from neuroclamp.analysis._units import MV, UA_PER_CM2, UNITLESS
from neuroclamp.analysis.ap_metrics import (
    APAnalysisResult,
    _count_spikes_before,
    analyze_aps,
)


@dataclasses.dataclass(frozen=True)
class SagPoint:
    """Sag and rebound measurements for a single hyperpolarizing current step.

    Attributes:
        current_step: Injected current amplitude during the step (µA/cm²,
            negative).
        peak_voltage: Most negative membrane voltage reached during the step
            (mV).
        steady_state_voltage: Mean membrane voltage over the trailing
            ``steady_state_fraction`` of the step (mV).
        sag_amplitude: Depolarizing drift during the step in mV
            (``steady_state_voltage − peak_voltage``; ≥ 0 when sag is
            present).
        rebound_spike_count: Number of action potentials detected in the
            ``rebound_window_ms`` immediately following step offset.  This is
            mechanism-agnostic: spikes from ICaT de-inactivation, Ih overshoot,
            or HH anode-break excitation are all counted.
        pre_stimulus_spike_count: Number of spikes that cross threshold before
            the step. With no current injected before the step, these are
            spontaneous.
    """

    current_step: float = dataclasses.field(metadata=UA_PER_CM2)
    peak_voltage: float = dataclasses.field(metadata=MV)
    steady_state_voltage: float = dataclasses.field(metadata=MV)
    sag_amplitude: float = dataclasses.field(metadata=MV)
    rebound_spike_count: int = dataclasses.field(metadata=UNITLESS)
    pre_stimulus_spike_count: int = dataclasses.field(metadata=UNITLESS)


@dataclasses.dataclass(frozen=True)
class HyperpolarizationAnalysisResult:
    """Complete hyperpolarization analysis from a multi-sweep simulation.

    Points are stored in ascending order of current step (most negative first).
    Convenience properties extract each field across all points.

    Attributes:
        points: Per-step measurements, one entry per sweep, sorted by
            ascending (most negative) current amplitude.
    """

    points: list[SagPoint]

    @property
    def current_steps(self) -> list[float]:
        """Injected current amplitudes (µA/cm²), most negative first."""
        return [p.current_step for p in self.points]

    @property
    def sag_amplitudes(self) -> list[float]:
        """Sag amplitude (mV) at each step, sorted with most negative step first."""
        return [p.sag_amplitude for p in self.points]

    @property
    def rebound_spike_counts(self) -> list[int]:
        """Rebound spike count at each step, sorted with most negative step first."""
        return [p.rebound_spike_count for p in self.points]

    @property
    def fires_spontaneously(self) -> bool:
        """Whether any sweep has a spike before its step.

        A neuron that fires on its own also fires after the step, so its
        rebound spike counts include spontaneous spikes.
        """
        return any(p.pre_stimulus_spike_count > 0 for p in self.points)


def compute_sag_point(
    time: np.ndarray,
    voltage: np.ndarray,
    ap_result: APAnalysisResult,
    current_step: float,
    stim_start_ms: float,
    stim_end_ms: float,
    rebound_window_ms: float = 50.0,
    steady_state_fraction: float = 0.15,
) -> SagPoint:
    """Compute sag and rebound metrics for a single hyperpolarizing sweep.

    Peak voltage is the minimum of the voltage trace during the step.
    Steady-state voltage is the mean over the last ``steady_state_fraction`` of
    the step duration.  Rebound spikes are the spikes in ``ap_result`` whose
    peak time falls within ``[stim_end_ms, stim_end_ms + rebound_window_ms]``.
    The count is mechanism-agnostic: ICaT de-inactivation, Ih overshoot, and
    HH anode-break excitation all contribute equally.  Spikes whose threshold
    time is before ``stim_start_ms`` are counted in
    ``pre_stimulus_spike_count``.

    Detect the sweep's spikes first, for example
    ``compute_sag_point(time, voltage, analyze_aps(time, voltage), ...)``.

    Args:
        time: Time axis array in ms.
        voltage: Membrane voltage array in mV, same length as ``time``.
        ap_result: The spike analysis of the sweep, from
            :func:`~neuroclamp.analysis.analyze_aps`.
        current_step: Injected current amplitude during the step (µA/cm²).
        stim_start_ms: Start of the current step in ms.
        stim_end_ms: End of the current step in ms.
        rebound_window_ms: Duration of the post-step window in which rebound
            spikes are counted (ms).
        steady_state_fraction: Fraction of the step duration used to compute
            the steady-state voltage (trailing portion of the step).

    Returns:
        A :class:`SagPoint` with sag and rebound measurements for this sweep.

    Raises:
        ValueError: If the step, or its trailing steady-state portion, holds
            no samples.
    """
    step_mask = (time >= stim_start_ms) & (time < stim_end_ms)
    if not np.any(step_mask):
        raise ValueError(
            f"The step from {stim_start_ms} to {stim_end_ms} ms holds no samples."
        )
    peak_voltage = float(voltage[step_mask].min())

    ss_duration = (stim_end_ms - stim_start_ms) * steady_state_fraction
    ss_start = stim_end_ms - ss_duration
    ss_mask = (time >= ss_start) & (time < stim_end_ms)
    if not np.any(ss_mask):
        raise ValueError(
            f"The steady-state portion of the step, from {ss_start} to "
            f"{stim_end_ms} ms, holds no samples; increase steady_state_fraction."
        )
    steady_state_voltage = float(voltage[ss_mask].mean())

    sag_amplitude = max(0.0, steady_state_voltage - peak_voltage)

    rebound_end_ms = stim_end_ms + rebound_window_ms
    rebound_spikes = [
        s for s in ap_result.spikes if stim_end_ms <= s.peak_time <= rebound_end_ms
    ]

    return SagPoint(
        current_step=current_step,
        peak_voltage=peak_voltage,
        steady_state_voltage=steady_state_voltage,
        sag_amplitude=sag_amplitude,
        rebound_spike_count=len(rebound_spikes),
        pre_stimulus_spike_count=_count_spikes_before(ap_result, stim_start_ms),
    )


def analyze_hyperpolarization(
    time: np.ndarray,
    voltages: list[np.ndarray],
    current_steps: list[float],
    stim_start_ms: float,
    stim_end_ms: float,
    rebound_window_ms: float = 50.0,
) -> HyperpolarizationAnalysisResult:
    """Compute sag and rebound metrics from a multi-sweep hyperpolarization run.

    Calls :func:`compute_sag_point` for each sweep and assembles the results,
    sorted in ascending order of current step (most negative first).  Rebound
    spike counts are mechanism-agnostic; see the module docstring for the
    mechanisms that contribute in different neuron models.

    Args:
        time: Shared time axis in ms (same for all sweeps).
        voltages: List of membrane voltage arrays (mV), one per sweep.
        current_steps: Injected current amplitude (µA/cm²) for each sweep,
            parallel to ``voltages``.
        stim_start_ms: Start of the current step in ms.
        stim_end_ms: End of the current step in ms.
        rebound_window_ms: Duration of the post-step window in which rebound
            spikes are counted (ms).

    Returns:
        A :class:`HyperpolarizationAnalysisResult` with per-step measurements
        sorted by current amplitude (most negative first).
    """
    points = [
        compute_sag_point(
            time,
            voltage,
            analyze_aps(time, voltage),
            i_step,
            stim_start_ms,
            stim_end_ms,
            rebound_window_ms,
        )
        for voltage, i_step in zip(voltages, current_steps)
    ]
    points.sort(key=lambda p: p.current_step)
    return HyperpolarizationAnalysisResult(points=points)
