"""Action potential detection and metric extraction.

Provides :func:`analyze_aps` for extracting standard AP metrics from a
voltage trace, and :func:`analyze_aps_from_result` as a convenience wrapper
for :class:`~neuroclamp.clamp_simulations.SimulationResult` structured arrays.

Data classes:
    SpikeMetrics: Per-spike measurement record.
    APAnalysisResult: Aggregated AP analysis output.
"""

# Needed so that the SimulationResult annotation in analyze_aps_from_result is
# not evaluated eagerly at import time — SimulationResult is only imported
# under TYPE_CHECKING to avoid a circular dependency.
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from neuroclamp.analysis.units import HZ, MS, MV, UNITLESS

if TYPE_CHECKING:
    from neuroclamp.clamp_simulations import SimulationResult


@dataclasses.dataclass(frozen=True)
class SpikeMetrics:
    """Metrics for a single detected action potential.

    Attributes:
        index: Zero-based spike number within the trace.
        threshold_voltage: Membrane voltage at spike onset (mV), defined as
            the last point at or before the steepest part of the upstroke
            where dV/dt rises to the detection threshold.  A stimulus current
            strong enough to hold dV/dt above the detection threshold by
            itself hides the onset, and the value is then too negative.  A
            current that switches off partway up the upstroke can interrupt the
            rise, and the value is then a few mV too positive (see
            https://github.com/JCorson/neuroclamp/issues/555).
        threshold_time: Time of threshold crossing (ms).
        upstroke_start_time: Time at which dV/dt first rises to the detection
            threshold on the way to this spike (ms).  Earlier than
            ``threshold_time`` when a step edge or the rebound from an AHP
            comes before the onset, and otherwise equal to it.  Analyses use it
            to tell whether a spike began before, during or after a stimulus.
        peak_voltage: Maximum membrane voltage during the spike (mV).
        peak_time: Time of peak voltage (ms).
        rise_time: Duration from threshold crossing to peak (ms).
        half_width: Spike duration measured at the half-amplitude level
            between threshold voltage and peak voltage (ms).
        ahp_depth: Minimum membrane voltage after the spike trough (mV).
            ``None`` when no trough region is available (e.g. last spike
            with no subsequent data).
    """

    index: int = dataclasses.field(metadata=UNITLESS)
    threshold_voltage: float = dataclasses.field(metadata=MV)
    threshold_time: float = dataclasses.field(metadata=MS)
    upstroke_start_time: float = dataclasses.field(metadata=MS)
    peak_voltage: float = dataclasses.field(metadata=MV)
    peak_time: float = dataclasses.field(metadata=MS)
    rise_time: float = dataclasses.field(metadata=MS)
    half_width: float = dataclasses.field(metadata=MS)
    ahp_depth: float | None = dataclasses.field(metadata=MV)


@dataclasses.dataclass(frozen=True)
class APAnalysisResult:
    """Complete action potential analysis of a voltage trace.

    Attributes:
        spike_count: Number of detected spikes.
        spikes: Per-spike metrics for each detected spike.
        isis: Inter-spike intervals in ms (length = spike_count - 1).
        mean_threshold_voltage: Mean threshold voltage across all spikes (mV),
            or ``None`` when no spikes were detected.
        mean_peak_voltage: Mean peak voltage across all spikes (mV), or
            ``None`` when no spikes were detected.
        mean_rise_time: Mean rise time across all spikes (ms), or ``None``
            when no spikes were detected.
        mean_half_width: Mean half-width across all spikes (ms), or ``None``
            when no spikes were detected.
        mean_ahp_depth: Mean AHP depth across spikes that have a measurable
            trough (mV), or ``None`` when no such spikes exist.
        mean_isi: Mean inter-spike interval (ms), or ``None`` when fewer
            than two spikes were detected.
        firing_rate: Mean firing rate in Hz (``1000 / mean_isi``), or
            ``None`` when fewer than two spikes were detected.
    """

    spike_count: int = dataclasses.field(metadata=UNITLESS)
    spikes: list[SpikeMetrics]
    isis: list[float] = dataclasses.field(metadata=MS)
    mean_threshold_voltage: float | None = dataclasses.field(metadata=MV)
    mean_peak_voltage: float | None = dataclasses.field(metadata=MV)
    mean_rise_time: float | None = dataclasses.field(metadata=MS)
    mean_half_width: float | None = dataclasses.field(metadata=MS)
    mean_ahp_depth: float | None = dataclasses.field(metadata=MV)
    mean_isi: float | None = dataclasses.field(metadata=MS)
    firing_rate: float | None = dataclasses.field(metadata=HZ)


def _interpolate_crossing(
    time: np.ndarray,
    voltage: np.ndarray,
    level: float,
    start: int,
    end: int,
    rising: bool,
) -> float:
    """Find the sub-sample time at which voltage crosses a level.

    Searches the window ``time[start:end]`` / ``voltage[start:end]`` for the
    first crossing of ``level`` in the requested direction and returns the
    interpolated crossing time.  If no crossing is found the time of the
    sample closest to ``level`` is returned as a fallback.

    Args:
        time: Time array (ms).
        voltage: Voltage array (mV), same length as ``time``.
        level: Voltage level to find the crossing of (mV).
        start: Start index of the search window (inclusive).
        end: End index of the search window (exclusive).
        rising: If ``True`` search for an upward crossing; if ``False`` a
            downward crossing.

    Returns:
        Interpolated crossing time in ms.
    """
    seg_v = voltage[start:end]
    seg_t = time[start:end]

    if rising:
        above = seg_v >= level
        # First True after a False
        crossings = np.where(~above[:-1] & above[1:])[0]
    else:
        below = seg_v <= level
        crossings = np.where(~below[:-1] & below[1:])[0]

    if len(crossings) == 0:
        # Fallback: time of sample closest to level
        return float(seg_t[np.argmin(np.abs(seg_v - level))])

    i = crossings[0]
    # Linear interpolation between samples i and i+1
    v0, v1 = float(seg_v[i]), float(seg_v[i + 1])
    t0, t1 = float(seg_t[i]), float(seg_t[i + 1])
    frac = (level - v0) / (v1 - v0) if v1 != v0 else 0.0
    return t0 + frac * (t1 - t0)


def analyze_aps(
    time: np.ndarray,
    voltage: np.ndarray,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> APAnalysisResult:
    """Extract action potential metrics from a voltage trace.

    Spikes are detected by finding upward crossings of ``dvdt_threshold`` in
    the dV/dt signal.  For each candidate crossing the subsequent voltage peak
    is located.  Candidates are rejected when the peak is below
    ``min_spike_height`` or when the voltage has not fallen below
    ``min_spike_height`` since the previous spike's peak.  No minimum interval
    is imposed, so detection does not depend on the sampling rate as long as
    the trace resolves the spikes.

    A spike's threshold is the last crossing at or before the steepest point
    of its upstroke, which leaves out earlier crossings caused by the edge of a
    current step or the rebound from the previous spike's AHP.  The first of
    those crossings is kept as ``upstroke_start_time``.

    Strong noise, injected or in a recorded voltage, can carry the voltage back
    and forth through ``min_spike_height`` within one spike, which then counts
    as several.

    Args:
        time: Time array in ms, shape ``(N,)``.
        voltage: Membrane voltage in mV, shape ``(N,)``, same length as
            ``time``.
        dvdt_threshold: dV/dt value (mV/ms) used to identify spike onset.
            The default of 20 mV/ms is standard for HH-type models.
        min_spike_height: Minimum peak voltage (mV) for a candidate event to
            be classified as a spike.  Subthreshold oscillations typically
            peak well below 0 mV.  The voltage must also fall below this level
            between two spikes, so a value below the AHP troughs merges
            successive spikes into one.

    Returns:
        An :class:`APAnalysisResult` containing per-spike metrics and
        aggregate summary statistics.
    """
    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)

    n = len(time)
    if n < 2:
        return _empty_result()

    dt_arr = np.diff(time)
    dvdt = np.diff(voltage) / dt_arr  # length n-1

    # --- Step 1: upward threshold crossings in dV/dt ---
    above = dvdt >= dvdt_threshold
    # crossing at index i means dvdt[i] is the first sample >= threshold
    crossing_mask = np.zeros(len(dvdt), dtype=bool)
    crossing_mask[1:] = above[1:] & ~above[:-1]
    crossing_mask[0] = above[0]
    crossing_indices = np.where(crossing_mask)[0]

    spikes: list[SpikeMetrics] = []
    last_peak_idx: int | None = None

    for c_idx in crossing_indices.tolist():
        # A crossing starts a new spike only once the voltage has fallen below
        # min_spike_height since the last peak; before that it is a notch in
        # the same spike.
        if last_peak_idx is not None and (
            c_idx <= last_peak_idx
            or voltage[last_peak_idx : c_idx + 1].min() >= min_spike_height
        ):
            continue

        # --- Step 2: find peak after crossing ---
        # Scan forward until dV/dt drops below zero (voltage starts falling)
        search_start = c_idx + 1
        drop_indices = np.where(dvdt[search_start:] < 0)[0]
        if len(drop_indices) == 0:
            # Voltage never falls — peak is the last sample
            peak_idx = n - 1
        else:
            peak_idx = search_start + drop_indices[0]
            # The actual peak is the maximum in [c_idx, peak_idx]
            peak_idx = int(np.argmax(voltage[c_idx : peak_idx + 1])) + c_idx

        # Reject subthreshold events
        if voltage[peak_idx] < min_spike_height:
            continue

        # The upstroke can hold several crossings: a step edge or the rebound
        # from an AHP can exceed the threshold before the regenerative rise
        # does. The onset is the last one at or before the steepest point.
        upstroke_start_t = float(time[c_idx])
        steepest_idx = c_idx + int(np.argmax(dvdt[c_idx : peak_idx + 1]))
        onset_pos = np.searchsorted(crossing_indices, steepest_idx, side="right") - 1
        c_idx = int(crossing_indices[onset_pos])

        # --- Step 3: per-spike metrics ---
        thresh_v = float(voltage[c_idx])
        thresh_t = float(time[c_idx])
        peak_v = float(voltage[peak_idx])
        peak_t = float(time[peak_idx])
        rise_time = peak_t - thresh_t

        # Half-width: duration at half-amplitude level
        half_level = (thresh_v + peak_v) / 2.0
        rise_cross_t = _interpolate_crossing(
            time, voltage, half_level, c_idx, peak_idx + 1, rising=True
        )
        # Search for falling crossing after the peak
        fall_end = n
        fall_cross_t = _interpolate_crossing(
            time, voltage, half_level, peak_idx, fall_end, rising=False
        )
        half_width = fall_cross_t - rise_cross_t
        if half_width < 0:
            raise ValueError(
                f"Spike {len(spikes)}: computed half_width={half_width:.4f} ms is "
                f"negative (rise_cross_t={rise_cross_t:.4f}, "
                f"fall_cross_t={fall_cross_t:.4f}).  This indicates a bug in the "
                "crossing-detection logic."
            )

        spikes.append(
            SpikeMetrics(
                index=len(spikes),
                threshold_voltage=thresh_v,
                threshold_time=thresh_t,
                upstroke_start_time=upstroke_start_t,
                peak_voltage=peak_v,
                peak_time=peak_t,
                rise_time=rise_time,
                half_width=half_width,
                ahp_depth=None,  # filled in below once all peaks are known
            )
        )
        last_peak_idx = peak_idx

    if not spikes:
        return _empty_result()

    # --- Step 4: AHP depth ---
    # Collect peak indices again from the SpikeMetrics for the AHP window.
    peak_times = [s.peak_time for s in spikes]
    thresh_times = [s.threshold_time for s in spikes]

    for i, spike in enumerate(spikes):
        p_t = peak_times[i]
        # AHP window: from peak to the next threshold crossing (or end of trace)
        ahp_end_t = thresh_times[i + 1] if i + 1 < len(spikes) else float(time[-1])
        p_idx = int(np.searchsorted(time, p_t))
        ahp_end_idx = int(np.searchsorted(time, ahp_end_t))
        if ahp_end_idx > p_idx:
            spikes[i] = dataclasses.replace(
                spike, ahp_depth=float(np.min(voltage[p_idx : ahp_end_idx + 1]))
            )

    # --- Step 5: ISIs ---
    isis = [peak_times[i + 1] - peak_times[i] for i in range(len(peak_times) - 1)]

    # --- Step 6: summary statistics ---
    mean_thresh = float(np.mean([s.threshold_voltage for s in spikes]))
    mean_peak = float(np.mean([s.peak_voltage for s in spikes]))
    mean_rise = float(np.mean([s.rise_time for s in spikes]))
    mean_hw = float(np.mean([s.half_width for s in spikes]))

    ahp_values = [s.ahp_depth for s in spikes if s.ahp_depth is not None]
    mean_ahp: float | None = float(np.mean(ahp_values)) if ahp_values else None

    mean_isi: float | None = float(np.mean(isis)) if isis else None
    firing_rate: float | None = (1000.0 / mean_isi) if mean_isi is not None else None

    return APAnalysisResult(
        spike_count=len(spikes),
        spikes=spikes,
        isis=isis,
        mean_threshold_voltage=mean_thresh,
        mean_peak_voltage=mean_peak,
        mean_rise_time=mean_rise,
        mean_half_width=mean_hw,
        mean_ahp_depth=mean_ahp,
        mean_isi=mean_isi,
        firing_rate=firing_rate,
    )


def analyze_aps_from_result(
    result: SimulationResult,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> APAnalysisResult:
    """Extract AP metrics from a :class:`~neuroclamp.SimulationResult`.

    Convenience wrapper around :func:`analyze_aps` that pulls the ``"time"``
    and ``"voltage"`` fields from the structured array.

    Args:
        result: A structured NumPy array returned by
            :func:`~neuroclamp.simulate_current_clamp` or the voltage-clamp
            equivalents.  Must contain ``"time"`` and ``"voltage"`` fields.
        dvdt_threshold: dV/dt threshold for spike onset detection (mV/ms).
        min_spike_height: Minimum peak voltage for a valid spike (mV), and the
            level the voltage must fall below between two spikes.

    Returns:
        An :class:`APAnalysisResult`.
    """
    return analyze_aps(
        result["time"],
        result["voltage"],
        dvdt_threshold=dvdt_threshold,
        min_spike_height=min_spike_height,
    )


def _empty_result() -> APAnalysisResult:
    """Return an APAnalysisResult representing a trace with no detected spikes.

    Returns:
        An :class:`APAnalysisResult` with ``spike_count`` of 0 and all
        summary fields set to ``None``.
    """
    return APAnalysisResult(
        spike_count=0,
        spikes=[],
        isis=[],
        mean_threshold_voltage=None,
        mean_peak_voltage=None,
        mean_rise_time=None,
        mean_half_width=None,
        mean_ahp_depth=None,
        mean_isi=None,
        firing_rate=None,
    )


def _count_spikes_before(ap_result: APAnalysisResult, time_ms: float) -> int:
    """Count the spikes whose upstroke starts before a time.

    This is the test for spontaneous firing: a spike whose upstroke starts
    before the stimulus window cannot have been evoked by it.  A spike whose
    upstroke starts exactly at ``time_ms`` is not counted.

    Args:
        ap_result: The spike analysis of one sweep.
        time_ms: The time before which spikes are counted (ms).

    Returns:
        The number of spikes with ``upstroke_start_time < time_ms``.
    """
    return sum(s.upstroke_start_time < time_ms for s in ap_result.spikes)
