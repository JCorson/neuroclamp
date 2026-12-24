"""The passive membrane properties record, and spike-free spans of a trace.

:class:`PassiveProperties` holds what
:func:`~neuroclamp.analysis.membrane_test.run_membrane_test` measures.  The
conversions turn per-area values into the absolute values of a cell, and
:func:`is_subthreshold` and :func:`longest_subthreshold_run` find the parts of
a voltage trace without spikes.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from neuroclamp.analysis.ap_metrics import analyze_aps
from neuroclamp.analysis.units import (
    CM2,
    KOHM_CM2,
    MOHM,
    MS,
    PF,
    UF_PER_CM2,
)

#: Guard padding (ms) trimmed *before* the start of a detected spike's upstroke
#: when carving out the spike-free portion of a trace.  Spike onset is sharp,
#: so a small pad suffices.
_SPIKE_GUARD_PRE_MS: float = 2.0

#: Guard padding (ms) trimmed *after* a detected spike's peak.  Must be long
#: enough to clear the after-hyperpolarization so the recovered segment carries
#: only the linear subthreshold response.
_SPIKE_GUARD_POST_MS: float = 20.0


@dataclasses.dataclass(frozen=True)
class PassiveProperties:
    """Input resistance, time constant and capacitance of a passive membrane.

    The per-area density values (``input_resistance``, ``membrane_capacitance``)
    are always populated.  When the neuron declares its membrane area
    (``area_cm2``), the absolute counterparts (``input_resistance_mohm``,
    ``membrane_capacitance_pf``) are filled in too.
    ``time_constant`` is the same numeric value in both modes — τₘ = R · C is
    invariant to the per-area / absolute conversion.

    Attributes:
        input_resistance: Input resistance in kΩ·cm² (R_in = ΔV / ΔI where
            ΔV is in mV and ΔI is in µA/cm²).
        time_constant: Membrane time constant in ms.
        membrane_capacitance: Membrane capacitance τ_m / R_in in µF/cm².
        input_resistance_mohm: Absolute input resistance in MΩ when
            ``area_cm2`` is set; ``None`` otherwise.
        membrane_capacitance_pf: Absolute membrane capacitance in pF when
            ``area_cm2`` is set; ``None`` otherwise.
        area_cm2: Membrane surface area in cm² used to compute the absolute
            values.  ``None`` when the neuron declares no area.
    """

    input_resistance: float = dataclasses.field(metadata=KOHM_CM2)
    time_constant: float = dataclasses.field(metadata=MS)
    membrane_capacitance: float = dataclasses.field(metadata=UF_PER_CM2)
    input_resistance_mohm: float | None = dataclasses.field(default=None, metadata=MOHM)
    membrane_capacitance_pf: float | None = dataclasses.field(default=None, metadata=PF)
    area_cm2: float | None = dataclasses.field(default=None, metadata=CM2)


def density_to_absolute_r_in(
    input_resistance_kohm_cm2: float,
    area_cm2: float | None,
) -> float | None:
    """Convert per-area input resistance (kΩ·cm²) to absolute MΩ.

    Derivation: ``R_in [kΩ·cm²] / area [cm²] = R_n [kΩ] = R_n [MΩ] × 1000``,
    so ``R_n [MΩ] = R_in / area / 1000``.

    Args:
        input_resistance_kohm_cm2: Per-area input resistance in kΩ·cm².
        area_cm2: Total membrane surface area in cm².  ``None`` or
            non-positive returns ``None``.

    Returns:
        Absolute input resistance in MΩ, or ``None`` when ``area_cm2`` is
        ``None`` or not strictly positive.
    """
    if area_cm2 is None or area_cm2 <= 0:
        return None
    return input_resistance_kohm_cm2 / area_cm2 / 1000.0


def density_to_absolute_c_m(
    c_m_uf_cm2: float | None,
    area_cm2: float | None,
) -> float | None:
    """Convert per-area membrane capacitance (µF/cm²) to absolute pF.

    Derivation: ``C [pF] = C_m [µF/cm²] × area [cm²] × 1e6``.

    Args:
        c_m_uf_cm2: Per-area membrane capacitance in µF/cm².  ``None`` returns
            ``None``.
        area_cm2: Total membrane surface area in cm².  ``None`` or
            non-positive returns ``None``.

    Returns:
        Absolute capacitance in pF, or ``None`` when either input is ``None``
        or ``area_cm2`` is not strictly positive.
    """
    if c_m_uf_cm2 is None or area_cm2 is None or area_cm2 <= 0:
        return None
    return c_m_uf_cm2 * area_cm2 * 1e6


def is_subthreshold(
    time: np.ndarray,
    voltage: np.ndarray,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> bool:
    """Return ``True`` when a voltage trace contains no detected action potentials.

    Args:
        time: Time array in ms, shape ``(N,)``.
        voltage: Membrane voltage in mV, shape ``(N,)``, same length as
            ``time``.
        dvdt_threshold: dV/dt value (mV/ms) used to identify spike onset.
        min_spike_height: Minimum peak voltage (mV) for a candidate event to
            be classified as a spike.

    Returns:
        ``True`` if no spikes are detected, ``False`` otherwise.
    """
    result = analyze_aps(
        time,
        voltage,
        dvdt_threshold=dvdt_threshold,
        min_spike_height=min_spike_height,
    )
    return result.spike_count == 0


def longest_subthreshold_run(
    time: np.ndarray,
    voltage: np.ndarray,
    *,
    dvdt_threshold: float = 20.0,
    min_spike_height: float = -20.0,
) -> tuple[int, int] | None:
    """Find the longest contiguous spike-free span of a voltage trace.

    Runs :func:`analyze_aps` to locate spikes, excises a guard-padded window
    around each one — from :data:`_SPIKE_GUARD_PRE_MS` before its threshold
    crossing to :data:`_SPIKE_GUARD_POST_MS` after its peak, so the
    after-hyperpolarization transient is removed too — and returns the widest
    remaining gap.  When the trace contains no spikes the whole trace is
    returned.

    Args:
        time: Time array in ms, shape ``(N,)``, ascending.
        voltage: Membrane voltage in mV, shape ``(N,)``, same length as
            ``time``.
        dvdt_threshold: dV/dt value (mV/ms) used to identify spike onset.
        min_spike_height: Minimum peak voltage (mV) for a candidate event to be
            classified as a spike.

    Returns:
        Half-open index bounds ``(start_idx, stop_idx)`` into ``time`` /
        ``voltage`` of the longest spike-free span (``(0, N)`` when there are no
        spikes), or ``None`` when no spike-free span exists — every sample falls
        inside a guard window.
    """
    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    n = time.size
    if n == 0:
        return None

    result = analyze_aps(
        time,
        voltage,
        dvdt_threshold=dvdt_threshold,
        min_spike_height=min_spike_height,
    )
    if result.spike_count == 0:
        return (0, n)

    # Merge the guard-padded "bad" time intervals around each spike.
    intervals = sorted(
        (
            s.upstroke_start_time - _SPIKE_GUARD_PRE_MS,
            s.peak_time + _SPIKE_GUARD_POST_MS,
        )
        for s in result.spikes
    )
    merged: list[list[float]] = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    # Spike-free time gaps: before the first interval, between consecutive
    # intervals, and after the last interval.
    gaps: list[tuple[float, float]] = [(float(time[0]), merged[0][0])]
    for idx in range(len(merged) - 1):
        gaps.append((merged[idx][1], merged[idx + 1][0]))
    gaps.append((merged[-1][1], float(time[-1])))

    best: tuple[int, int] | None = None
    best_span = 0.0
    for gap_start, gap_end in gaps:
        if gap_end <= gap_start:
            continue
        start_idx = int(np.searchsorted(time, gap_start, side="left"))
        stop_idx = int(np.searchsorted(time, gap_end, side="right"))
        if stop_idx - start_idx < 2:
            continue
        span = float(time[stop_idx - 1] - time[start_idx])
        if span > best_span:
            best_span = span
            best = (start_idx, stop_idx)
    return best
