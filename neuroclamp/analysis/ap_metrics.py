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

#: Voltage rise (mV) over which dV/dt must grow for the upstroke to count as
#: regenerative.  Shorter spans mistake the brief slowing caused by a current
#: that switches off during an upstroke for the end of passive charging; longer
#: ones miss short stretches of passive charging.  The charging rate is the mean
#: dV/dt over the same span.
_STALL_SPAN_MV = 6.0

#: Voltage span (mV) over which dV/dt is averaged to find where it climbs past the
#: charging rate.  Noise on single samples averages out, while a fast upstroke,
#: which covers 1 mV or more between two samples, is hardly smoothed.
_ONSET_SPAN_MV = 2.0

#: Largest dV/dt of a stall, as a fraction of the steepest dV/dt of the upstroke,
#: while dV/dt has not grown since it first crossed the detection threshold.
#: Such a rise is passive so far, and a cell with a slow upstroke can charge at a
#: sizable fraction of its steepest dV/dt.
_STALL_MAX_FRACTION = 0.5

#: The same limit once dV/dt has grown.  The upstroke may then have begun, and a
#: current that switches off slows it without ending it.
_STALL_MAX_FRACTION_AFTER_GROWTH = 0.25

#: Fraction by which dV/dt must exceed an earlier level to count as growing: over
#: the stall span, when choosing between the two limits above, and at the onset.
#: Under a strong current dV/dt levels off before the upstroke without falling,
#: and the onset of a slowly accelerating upstroke would otherwise jump by several
#: mV between nearly equal currents.
_ONSET_MARGIN = 0.05


@dataclasses.dataclass(frozen=True)
class SpikeMetrics:
    """Metrics for a single detected action potential.

    Attributes:
        index: Zero-based spike number within the trace.
        threshold_voltage: Membrane voltage at spike onset (mV): the start
            of the regenerative upstroke, where dV/dt rises above both the
            detection threshold and the rate at which the stimulus current
            alone charges the membrane.
        threshold_time: Time of spike onset (ms).
        upstroke_start_time: Time at which dV/dt first rises to the detection
            threshold on the way to this spike (ms).  Earlier than
            ``threshold_time`` when a step edge, the rebound from an AHP or
            noise reaches that level before the onset, and otherwise equal to
            it.  Analyses use it to tell whether a spike began before, during or
            after a stimulus.
        peak_voltage: Maximum membrane voltage during the spike (mV).
        peak_time: Time of peak voltage (ms).
        rise_time: Duration from spike onset to peak (ms).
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


def _mean_dvdt(voltage: np.ndarray, dvdt: np.ndarray, span: float) -> np.ndarray:
    """Average dV/dt over a voltage span centered on each sample.

    A span in voltage rather than time covers many samples of slow charging and
    few of a fast upstroke, so it suppresses noise in the first without blurring
    the second.  Every sample has the same weight, whatever the sample interval.

    Args:
        voltage: Voltage (mV).  Does not decrease.
        dvdt: dV/dt (mV/ms) at the same samples.
        span: Width of the voltage span (mV).  It is cut short at the ends of
            ``voltage``.

    Returns:
        The mean dV/dt (mV/ms) at each sample.
    """
    first = np.searchsorted(voltage, voltage - span / 2.0, side="left")
    last = np.searchsorted(voltage, voltage + span / 2.0, side="right")
    total = np.concatenate(([0.0], np.cumsum(dvdt)))
    return (total[last] - total[first]) / (last - first)


def _onset_index(voltage: np.ndarray, dvdt: np.ndarray, dvdt_threshold: float) -> int:
    """Find where the regenerative upstroke of a spike starts.

    A current that charges the membrane passively gives a dV/dt that stays level
    or falls as the voltage rises, while the sodium current of an upstroke makes
    dV/dt grow with voltage.  The rise is stalled where dV/dt is no more than
    ``_ONSET_MARGIN`` higher than it was ``_STALL_SPAN_MV`` lower and well below
    its steepest value, by a wider margin if it has already grown since the first
    sample.  The onset is the last point at which dV/dt climbs past its lowest
    stalled value, or past ``dvdt_threshold`` if that is higher.  A rise that
    never stalls is taken as regenerative from where it first reaches
    ``dvdt_threshold``.

    These comparisons use dV/dt averaged over a voltage span, because noise
    decides which single sample is the lowest or the first above a level.  The
    onset is then the first sample from there on whose own dV/dt reaches the
    level, since an average starts to climb before a sharp corner does.

    Args:
        voltage: Voltage (mV) from the first crossing of ``dvdt_threshold`` to
            the steepest point of the upstroke, inclusive.  Does not decrease.
        dvdt: dV/dt (mV/ms) at the same samples.  The last value is the largest.
        dvdt_threshold: dV/dt value used to detect the spike (mV/ms).

    Returns:
        The index of the onset in ``voltage``.
    """
    growth = 1.0 + _ONSET_MARGIN
    rate = _mean_dvdt(voltage, dvdt, _STALL_SPAN_MV)
    lower = np.searchsorted(voltage, voltage - _STALL_SPAN_MV, side="right") - 1
    grown = np.maximum.accumulate(rate) > growth * rate[0]
    fraction = np.where(grown, _STALL_MAX_FRACTION_AFTER_GROWTH, _STALL_MAX_FRACTION)
    stalled = (
        (lower >= 0) & (rate <= growth * rate[lower]) & (rate < fraction * dvdt[-1])
    )

    onset_rate = _mean_dvdt(voltage, dvdt, _ONSET_SPAN_MV)
    if stalled.any():
        slowest = int(np.argmin(np.where(stalled, rate, np.inf)))
        level = max(dvdt_threshold, growth * float(rate[slowest]))
        below = np.flatnonzero(onset_rate[slowest:] < level)
        start = slowest + (int(below[-1]) + 1 if below.size else 0)
        # With few samples the average can stay below the level to the end.
        start = min(start, len(dvdt) - 1)
    else:
        level = dvdt_threshold
        start = int(np.argmax(onset_rate >= level))
    return start + int(np.argmax(dvdt[start:] >= level))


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

    A spike's threshold is the start of its regenerative upstroke: the last
    point before the steepest part where dV/dt climbs past ``dvdt_threshold``
    and, if the stimulus current alone charges the membrane faster than that,
    past the rate of that charging.  The edge of a current step and the rebound
    from the previous spike's AHP are thereby left out.  The first crossing of
    ``dvdt_threshold`` is kept as ``upstroke_start_time``.

    The charging rate shows only where dV/dt stops growing over several mV
    before the upstroke.  Where it does not, because the current is extremely
    strong or starts when the voltage is already close to threshold, the reported
    threshold is near the first crossing and can be too negative.  In the
    fast-spiking interneuron preset this starts near 140 uA/cm2 at 40 kHz, and
    at weaker currents at lower sampling rates (near 105 uA/cm2 at 10 kHz).  A
    strong current that switches off just before or during an upstroke can move
    the threshold by 10 mV or more in either direction.

    Strong noise, injected or in a recorded voltage, can carry the voltage back
    and forth through ``min_spike_height`` within one spike, which then counts
    as several.  Thresholds are more sensitive.  Recording noise of 0.05 mV (SD)
    at 40 kHz typically moves them by less than 1 mV, but 0.1 mV can move single
    ones by more than 5 mV, so low-pass filter a noisy recording first.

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

        # A step edge or the rebound from an AHP can exceed the dV/dt threshold
        # before the regenerative rise does, so the onset can come later than
        # the first crossing.
        upstroke_start_t = float(time[c_idx])
        steepest_idx = c_idx + int(np.argmax(dvdt[c_idx : peak_idx + 1]))
        rise = slice(c_idx, steepest_idx + 1)
        c_idx += _onset_index(voltage[rise], dvdt[rise], dvdt_threshold)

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
        # AHP window: from peak to the next spike's onset (or end of trace)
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
