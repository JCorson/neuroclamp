"""Sag and rebound analysis of a family of hyperpolarizing current steps.

:func:`analyze_hyperpolarization` measures voltage sag (the
depolarizing drift during a negative current step) and counts rebound spikes at
step offset in each negative step of a current-clamp :class:`~neuroclamp.ClampRun`,
using :func:`compute_sag_point` for each sweep.

Voltage sag is driven mainly by Ih (HCN channels), in the neurons that express
those channels (cortical pyramidal, thalamic relay, TRN, CA1, STN, dopaminergic,
Purkinje).  It is not specific to Ih: K⁺ currents that are open at rest and
close on hyperpolarization, such as the squid axon's delayed rectifier and the
M-current, also let the voltage relax back while it stays above E_K, where they
carry outward current.

Rebound spikes arise from several distinct biophysical mechanisms depending on the
neuron model:

- **ICaT de-inactivation** (thalamic relay, TRN, STN, Purkinje): sustained
  hyperpolarization removes T-type Ca²⁺ channel inactivation; on release the
  low-threshold ICaT activates and drives a post-inhibitory burst.
- **Ih-driven overshoot** (dopaminergic, cortical pyramidal): Ih activated during
  the step continues to conduct after release, transiently depolarizing the
  membrane above threshold in high-excitability cells.  In the cortical pyramidal
  cell, INaP carries the last part of the way to threshold.
- **HH anode-break excitation** (squid giant axon): deep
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

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from neuroclamp.analysis._run_checks import _require_step_family
from neuroclamp.analysis.ap_metrics import APAnalysisResult, _count_spikes_before
from neuroclamp.analysis.run_spikes import RunAPAnalysisResult, _every_sweep_aps
from neuroclamp.analysis.units import MV, UA_PER_CM2, UNITLESS

if TYPE_CHECKING:
    from neuroclamp.runs import ClampRun

# Length (ms) of the window just before the step whose mean is the baseline.
_BASELINE_WINDOW_MS = 10.0

# Smallest peak deflection (mV) that has a sag ratio. The mean of a flat
# baseline can differ from its samples by floating-point rounding, and a ratio
# to a deflection of that size would be meaningless.
_MIN_DEFLECTION_MV = 1e-6


@dataclasses.dataclass(frozen=True)
class SagPoint:
    """Sag and rebound measurements for a single hyperpolarizing current step.

    Attributes:
        current_step: Amplitude of the current step (µA/cm², negative),
            relative to the protocol's holding current.
        baseline_voltage: Mean membrane voltage over the last 10 ms before the
            step (mV), or ``None`` when there are no samples there or a spike
            falls within ``min_quiet_ms`` of the step, since the voltage may
            then still be recovering from the spike.
        peak_voltage: Most negative membrane voltage reached during the step
            (mV).
        steady_state_voltage: Mean membrane voltage over the trailing
            ``steady_state_fraction`` of the step (mV).
        sag_amplitude: Depolarizing drift during the step in mV
            (``steady_state_voltage − peak_voltage``; ≥ 0 when sag is
            present).  Spikes during the step distort it.
        sag_ratio: Fraction of the peak deflection that relaxes back by the
            end of the step, ``(steady_state_voltage − peak_voltage) /
            (baseline_voltage − peak_voltage)``.  0 means no sag, and a larger
            ratio means more.  The steady-state over peak deflection, also
            called "sag ratio", is ``1 − sag_ratio``.  ``None`` when there is
            no baseline, when the neuron spikes during the step, or when the
            step does not hyperpolarize it.
        rebound_spike_count: Number of action potentials detected in the
            ``rebound_window_ms`` immediately following step offset.  This is
            mechanism-agnostic: spikes from ICaT de-inactivation, Ih overshoot,
            or HH anode-break excitation are all counted.
        pre_stimulus_spike_count: Number of spikes whose upstroke starts before
            the step. In a run that starts at rest, the neuron fires these
            without a step: spontaneously, or under the holding current.
    """

    current_step: float = dataclasses.field(metadata=UA_PER_CM2)
    baseline_voltage: float | None = dataclasses.field(metadata=MV)
    peak_voltage: float = dataclasses.field(metadata=MV)
    steady_state_voltage: float = dataclasses.field(metadata=MV)
    sag_amplitude: float = dataclasses.field(metadata=MV)
    sag_ratio: float | None = dataclasses.field(metadata=UNITLESS)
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
        """Step amplitudes (µA/cm²), most negative first."""
        return [p.current_step for p in self.points]

    @property
    def sag_amplitudes(self) -> list[float]:
        """Sag amplitude (mV) at each step, sorted with most negative step first."""
        return [p.sag_amplitude for p in self.points]

    @property
    def sag_ratios(self) -> list[float | None]:
        """Sag ratio at each step, sorted with most negative step first.

        The ratio varies with the voltage each step reaches, as Ih activation
        does, so compare it at matched steps rather than averaging it.  See
        :class:`SagPoint` for the definition and when it is ``None``.
        """
        return [p.sag_ratio for p in self.points]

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
    min_quiet_ms: float = 50.0,
) -> SagPoint:
    """Compute sag and rebound metrics for a single hyperpolarizing sweep.

    Peak voltage is the minimum of the voltage trace during the step.
    Steady-state voltage is the mean over the last ``steady_state_fraction`` of
    the step duration.  Baseline voltage is the mean over the last 10 ms before
    the step, or over the samples there are if the trace starts later.  A spike
    before the step leaves a baseline if the neuron has been quiet for
    ``min_quiet_ms`` by step onset, long enough for a typical
    afterhyperpolarization to end; a slower one still biases it.  Rebound spikes
    are the spikes in ``ap_result`` whose peak time falls within
    ``[stim_end_ms, stim_end_ms + rebound_window_ms]``.
    The count is mechanism-agnostic: ICaT de-inactivation, Ih overshoot, and
    HH anode-break excitation all contribute equally.  Spikes whose threshold
    time is before ``stim_start_ms`` are counted in
    ``pre_stimulus_spike_count``.

    The sag ratio is ``(steady state − peak) / (baseline − peak)``; see
    :class:`SagPoint` for when it is ``None``.  It depends on the step
    duration, so compare it only between steps that last equally long:

    - If the voltage is still falling at the end of the step, the steady-state
      mean lies above the minimum and a passive response has a small positive
      ratio.  For an exponential response this is at most half of
      ``steady_state_fraction`` (0.075 by default), and below 0.004 once the
      step lasts five membrane time constants.
    - If Ih is still activating at the end of the step, the ratio is smaller
      than it would be after a longer step.

    Detect the sweep's spikes first, for example
    ``compute_sag_point(time, voltage, analyze_aps(time, voltage), ...)``.

    Args:
        time: Time axis array in ms.
        voltage: Membrane voltage array in mV, same length as ``time``.
        ap_result: The spike analysis of the sweep, from
            :func:`~neuroclamp.analysis.analyze_aps`.
        current_step: Amplitude of the current step (µA/cm²), relative to the
            holding current.
        stim_start_ms: Start of the current step in ms.
        stim_end_ms: End of the current step in ms.
        rebound_window_ms: Duration of the post-step window in which rebound
            spikes are counted (ms).
        steady_state_fraction: Fraction of the step duration used to compute
            the steady-state voltage (trailing portion of the step).
        min_quiet_ms: Time without spikes needed just before the step for a
            baseline voltage and a sag ratio (ms). The baseline's own 10 ms
            must be free of spikes even when this is shorter.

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

    pre_stimulus_spike_count = _count_spikes_before(ap_result, stim_start_ms)
    quiet_start_ms = stim_start_ms - max(min_quiet_ms, _BASELINE_WINDOW_MS)
    is_quiet = not any(
        s.upstroke_start_time < stim_start_ms and s.peak_time > quiet_start_ms
        for s in ap_result.spikes
    )
    baseline_mask = (time >= stim_start_ms - _BASELINE_WINDOW_MS) & (
        time < stim_start_ms
    )
    baseline_voltage = None
    if is_quiet and np.any(baseline_mask):
        baseline_voltage = float(voltage[baseline_mask].mean())

    spikes_by_step_end = _count_spikes_before(ap_result, stim_end_ms)
    fires_during_step = spikes_by_step_end > pre_stimulus_spike_count
    sag_ratio = None
    if baseline_voltage is not None and not fires_during_step:
        peak_deflection = baseline_voltage - peak_voltage
        if peak_deflection > _MIN_DEFLECTION_MV:
            sag_ratio = sag_amplitude / peak_deflection

    rebound_end_ms = stim_end_ms + rebound_window_ms
    rebound_spikes = [
        s for s in ap_result.spikes if stim_end_ms <= s.peak_time <= rebound_end_ms
    ]

    return SagPoint(
        current_step=current_step,
        baseline_voltage=baseline_voltage,
        peak_voltage=peak_voltage,
        steady_state_voltage=steady_state_voltage,
        sag_amplitude=sag_amplitude,
        sag_ratio=sag_ratio,
        rebound_spike_count=len(rebound_spikes),
        pre_stimulus_spike_count=pre_stimulus_spike_count,
    )


def analyze_hyperpolarization(
    run: ClampRun,
    *,
    ap_results: RunAPAnalysisResult | None = None,
    rebound_window_ms: float = 50.0,
    min_quiet_ms: float = 50.0,
) -> HyperpolarizationAnalysisResult:
    """Compute sag and rebound metrics from a family of hyperpolarizing steps.

    The step window and each sweep's amplitude come from the run's protocol,
    and :func:`compute_sag_point` measures each sweep with a negative step;
    sweeps with a zero or positive step are left out. Rebound spike counts are
    mechanism-agnostic; see the module docstring for the mechanisms that
    contribute in different neuron models. Pass the run's spike analysis as
    ``ap_results`` to reuse it; to detect spikes with other thresholds, pass
    ``analyze_run_aps(run, dvdt_threshold=...)``.

    Args:
        run: A current-clamp run of a Step protocol with at least two sweeps
            and at least one negative step.
        ap_results: The run's spike analysis from
            :func:`~neuroclamp.analysis.analyze_run_aps` over every sweep, or
            ``None`` to detect spikes with its default thresholds.
        rebound_window_ms: Duration of the post-step window in which rebound
            spikes are counted (ms).
        min_quiet_ms: Time without spikes needed just before the step for a
            baseline voltage and a sag ratio (ms).

    Returns:
        A :class:`HyperpolarizationAnalysisResult` with one point per negative
        step, sorted by current amplitude (most negative first).

    Raises:
        ValueError: If the run is not a current-clamp Step run, has fewer than
            two sweeps, a step with no duration or no negative step, or
            ``ap_results`` does not cover every sweep of the run in order.
    """
    levels = _require_step_family(run, "A hyperpolarization analysis")
    if not any(level < 0.0 for level in levels):
        raise ValueError(
            "analyze_hyperpolarization needs at least one negative step, but "
            f"the run's steps are {levels} µA/cm²."
        )
    start, end = run.protocol.stimulus_window_ms
    per_sweep = _every_sweep_aps(run, ap_results)
    time = run.results["time"]
    voltage = run.results["voltage"]
    points = [
        compute_sag_point(
            time[i],
            voltage[i],
            ap,
            level,
            start,
            end,
            rebound_window_ms,
            min_quiet_ms=min_quiet_ms,
        )
        for i, (ap, level) in enumerate(zip(per_sweep, levels))
        if level < 0.0
    ]
    points.sort(key=lambda p: p.current_step)
    return HyperpolarizationAnalysisResult(points=points)
