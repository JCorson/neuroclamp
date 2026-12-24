"""F-I curve analysis of a family of current steps.

:func:`analyze_fi` scores every sweep of a current-clamp
:class:`~neuroclamp.ClampRun` with :func:`compute_fi_point`, taking the stimulus
window and step amplitudes from the run's protocol, and
:func:`estimate_rheobase` brackets the rheobase from the result.

Data classes:
    FIPoint: Per-step firing rate measurement record.
    FIAnalysisResult: Aggregated F-I analysis output.
    RheobaseEstimate: The rheobase and the steps that bracket it.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from neuroclamp.analysis._run_checks import _require_step_family
from neuroclamp.analysis.ap_metrics import APAnalysisResult, _count_spikes_before
from neuroclamp.analysis.run_spikes import RunAPAnalysisResult, _every_sweep_aps
from neuroclamp.analysis.units import HZ, UA_PER_CM2, UNITLESS

if TYPE_CHECKING:
    from neuroclamp.runs import ClampRun

#: Longest silence between the last spike and the end of a step, in units of
#: the step's longest inter-spike interval, for firing to count as lasting
#: throughout the step. A regular train ends within one interval of the end;
#: the margin allows for adaptation, which stretches the interval that the end
#: of the step cuts short.
_MAX_SILENCE_ISIS: float = 2.0


@dataclasses.dataclass(frozen=True)
class FIPoint:
    """Firing rate measurements for a single current step in an F-I protocol.

    Attributes:
        current_step: Amplitude of the current step (µA/cm²), relative to the
            protocol's holding current.
        spike_count: Number of spikes detected within the stimulus window.
        pre_stimulus_spike_count: Number of spikes that cross threshold before
            the stimulus window. In a run that starts at rest, the neuron fires
            these without a step: spontaneously, or under the holding current.
        mean_firing_rate: Mean firing rate in Hz (``1000 / mean_ISI``), or
            ``None`` when fewer than two spikes were detected. When
            ``fires_throughout`` is ``False`` it is the rate of the spikes
            before firing stopped, which can be far above the rate over the
            whole step.
        initial_firing_rate: Initial firing rate in Hz (``1000 / first_ISI``),
            or ``None`` when fewer than two spikes were detected.
        steady_state_firing_rate: Steady-state firing rate in Hz
            (``1000 / last_ISI``), or ``None`` when fewer than two spikes
            were detected.
        fires_throughout: ``True`` when the neuron fires at least twice and
            keeps firing until the end of the stimulus window: the silence
            after the last spike is at most twice the longest inter-spike
            interval. ``False`` for a silent step, a single spike, a burst at
            the onset of the step, and firing that stops in depolarization
            block.
    """

    current_step: float = dataclasses.field(metadata=UA_PER_CM2)
    spike_count: int = dataclasses.field(metadata=UNITLESS)
    pre_stimulus_spike_count: int = dataclasses.field(metadata=UNITLESS)
    mean_firing_rate: float | None = dataclasses.field(metadata=HZ)
    initial_firing_rate: float | None = dataclasses.field(metadata=HZ)
    steady_state_firing_rate: float | None = dataclasses.field(metadata=HZ)
    fires_throughout: bool


@dataclasses.dataclass(frozen=True)
class FIAnalysisResult:
    """Complete F-I analysis from a multi-sweep current clamp simulation.

    Points are stored in ascending order of current step.  The convenience
    properties ``current_steps``, ``mean_firing_rates``,
    ``initial_firing_rates``, and ``steady_state_firing_rates`` extract the
    corresponding field from each point on demand.

    Attributes:
        points: Per-step measurements, one entry per current step, sorted by
            ascending current amplitude.
    """

    points: list[FIPoint]

    @property
    def current_steps(self) -> list[float]:
        """Step amplitudes in µA/cm², sorted ascending."""
        return [p.current_step for p in self.points]

    @property
    def mean_firing_rates(self) -> list[float | None]:
        """Mean firing rate at each step (Hz), or ``None`` for silent steps."""
        return [p.mean_firing_rate for p in self.points]

    @property
    def initial_firing_rates(self) -> list[float | None]:
        """Initial firing rate at each step (Hz), or ``None`` for silent steps."""
        return [p.initial_firing_rate for p in self.points]

    @property
    def steady_state_firing_rates(self) -> list[float | None]:
        """Steady-state firing rate at each step (Hz), or ``None`` for silent steps."""
        return [p.steady_state_firing_rate for p in self.points]


@dataclasses.dataclass(frozen=True)
class RheobaseEstimate:
    """The rheobase of an F-I family and the steps that bracket it.

    For a neuron that does not fire spontaneously, the rheobase lies in
    ``(highest_silent_step, lowest_firing_step]``. For one that does, the
    steps are still reported, but a step may be silent only because it
    hyperpolarized the neuron, so they bracket no threshold.

    Under a holding current every current here is relative to it, and
    ``fires_spontaneously`` means that the held neuron fires.

    Attributes:
        rheobase: The estimated rheobase (µA/cm²), equal to
            ``lowest_firing_step``, or ``None`` when no step fires or the
            neuron fires spontaneously.
        lowest_firing_step: The weakest step with a spike in its stimulus
            window (µA/cm²), or ``None`` when no step fires.
        highest_silent_step: The strongest silent step below
            ``lowest_firing_step`` (µA/cm²); when no step fires, the
            strongest step tested. ``None`` when the weakest step tested
            already fires, so the rheobase may lie below the tested range.
        fires_spontaneously: ``True`` when the neuron fires with no injected
            current: a sweep has a spike before its stimulus window, or a step
            of zero or negative current fires.
    """

    rheobase: float | None = dataclasses.field(metadata=UA_PER_CM2)
    lowest_firing_step: float | None = dataclasses.field(metadata=UA_PER_CM2)
    highest_silent_step: float | None = dataclasses.field(metadata=UA_PER_CM2)
    fires_spontaneously: bool


def compute_fi_point(
    ap_result: APAnalysisResult,
    current_step: float,
    stim_start_ms: float,
    stim_end_ms: float,
) -> FIPoint:
    """Compute F-I metrics for one current step from its detected spikes.

    Restricts the analysis to spikes whose threshold time falls within the
    stimulus window ``[stim_start_ms, stim_end_ms]`` and derives firing rates
    from inter-spike intervals (ISIs) between consecutive spike peak times:

    - Mean firing rate: ``1000 / mean(ISIs)``
    - Initial firing rate: ``1000 / ISIs[0]`` (first ISI)
    - Steady-state firing rate: ``1000 / ISIs[-1]`` (last ISI)

    All three rates are ``None`` when fewer than two in-window spikes are
    detected. Spikes whose threshold time is before ``stim_start_ms`` are
    counted in ``pre_stimulus_spike_count``.

    The rates describe the spikes, not the silence after them, so
    ``fires_throughout`` tells whether firing lasted until ``stim_end_ms``.

    For a voltage trace, detect its spikes first:
    ``compute_fi_point(analyze_aps(time, voltage), ...)``.

    Args:
        ap_result: The spike analysis of the sweep, from
            :func:`~neuroclamp.analysis.analyze_aps`.
        current_step: Amplitude of the current step (µA/cm²), relative to the
            holding current.
        stim_start_ms: Start of the stimulus window in ms.
        stim_end_ms: End of the stimulus window in ms.

    Returns:
        An :class:`FIPoint` with spike counts and firing rate measurements for
        this current step.
    """
    in_window = [
        s for s in ap_result.spikes if stim_start_ms <= s.threshold_time <= stim_end_ms
    ]
    spike_count = len(in_window)
    pre_stimulus_spike_count = _count_spikes_before(ap_result, stim_start_ms)

    if spike_count < 2:
        return FIPoint(
            current_step=current_step,
            spike_count=spike_count,
            pre_stimulus_spike_count=pre_stimulus_spike_count,
            mean_firing_rate=None,
            initial_firing_rate=None,
            steady_state_firing_rate=None,
            fires_throughout=False,
        )

    peak_times = [s.peak_time for s in in_window]
    isis = [peak_times[i + 1] - peak_times[i] for i in range(len(peak_times) - 1)]

    return FIPoint(
        current_step=current_step,
        spike_count=spike_count,
        pre_stimulus_spike_count=pre_stimulus_spike_count,
        mean_firing_rate=1000.0 / float(np.mean(isis)),
        initial_firing_rate=1000.0 / isis[0],
        steady_state_firing_rate=1000.0 / isis[-1],
        fires_throughout=stim_end_ms - peak_times[-1] <= _MAX_SILENCE_ISIS * max(isis),
    )


def estimate_rheobase(fi_result: FIAnalysisResult) -> RheobaseEstimate:
    """Estimate the rheobase from F-I analysis results, with its bracket.

    The rheobase is the minimum injected current that elicits at least one
    action potential. It is identified as the lowest current step with a
    non-zero spike count in the stimulus window; a single spike qualifies even
    though it gives no ISI-derived firing rate. The true rheobase lies between
    the highest silent step below it and that step, so the estimate is only as
    precise as the spacing of the steps.

    A neuron that fires spontaneously has no rheobase: it fires with no
    injected current. It is reported as spontaneous when any sweep has a spike
    before its stimulus window, or when a step of zero or negative current
    fires. Start the run at rest (see :func:`~neuroclamp.starting_state`): a
    run that starts away from rest can fire at onset, and that spike would
    hide the rheobase.

    Steps are measured from the protocol's holding current, so for a held neuron
    this is the current to add to the hold, not the total injected current.

    Steps above the lowest firing step are ignored, so a curve that falls
    silent again at strong currents (depolarization block) does not change the
    estimate.

    Args:
        fi_result: F-I analysis result. Points may be in any order.

    Returns:
        A :class:`RheobaseEstimate`. Its ``rheobase`` is ``None`` when no step
        fires or the neuron fires spontaneously; when no step fires,
        ``highest_silent_step`` is the strongest step tested.
    """
    points = sorted(fi_result.points, key=lambda p: p.current_step)
    firing = [p.current_step for p in points if p.spike_count >= 1]
    lowest_firing = firing[0] if firing else None
    silent_below = [
        p.current_step
        for p in points
        if p.spike_count == 0
        and (lowest_firing is None or p.current_step < lowest_firing)
    ]
    highest_silent = silent_below[-1] if silent_below else None
    fires_spontaneously = any(p.pre_stimulus_spike_count > 0 for p in points) or (
        lowest_firing is not None and lowest_firing <= 0.0
    )
    return RheobaseEstimate(
        rheobase=None if fires_spontaneously else lowest_firing,
        lowest_firing_step=lowest_firing,
        highest_silent_step=highest_silent,
        fires_spontaneously=fires_spontaneously,
    )


def analyze_fi(
    run: ClampRun,
    *,
    ap_results: RunAPAnalysisResult | None = None,
) -> FIAnalysisResult:
    """Compute the F-I curve of a family of current steps.

    The stimulus window and each sweep's step amplitude come from the run's
    protocol, and :func:`compute_fi_point` scores each sweep. Pass the run's
    spike analysis as ``ap_results`` to reuse it; to detect spikes with other
    thresholds, pass ``analyze_run_aps(run, dvdt_threshold=...)``.

    A family of only negative steps is accepted and gives a silent curve; use
    :func:`~neuroclamp.analysis.analyze_hyperpolarization` for those.

    Args:
        run: A current-clamp run of a Step protocol with at least two sweeps.
        ap_results: The run's spike analysis from
            :func:`~neuroclamp.analysis.analyze_run_aps` over every sweep, or
            ``None`` to detect spikes with its default thresholds.

    Returns:
        An :class:`FIAnalysisResult` with one point per sweep, sorted by
        current amplitude. Pass it to :func:`estimate_rheobase` for the
        rheobase.

    Raises:
        ValueError: If the run is not a current-clamp Step run, has fewer than
            two sweeps or a step with no duration, or ``ap_results`` does not
            cover every sweep of the run in order.
    """
    levels = _require_step_family(run, "An F-I curve")
    start, end = run.protocol.stimulus_window_ms
    per_sweep = _every_sweep_aps(run, ap_results)
    points = [
        compute_fi_point(ap, level, start, end) for ap, level in zip(per_sweep, levels)
    ]
    points.sort(key=lambda p: p.current_step)
    return FIAnalysisResult(points=points)
