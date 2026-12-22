"""Tools that measure the membrane of a stored run's neuron.

``impedance`` analyzes a stored chirp run and returns its spectrum only when
asked for, thinned to ``MAX_SPECTRUM_POINTS`` frequencies.  ``membrane_test``
runs the library's membrane test on the neuron of any stored run, which
measures the passive membrane alone, as channel blockers would leave it.
"""

import dataclasses

import numpy as np

from neuroclamp.analysis import (
    ImpedanceProfile,
    PassiveProperties,
    analyze_impedance,
    run_membrane_test,
)
from neuroclamp.constants import FREQUENCY_RESPONSE

from .._limits import MAX_SPECTRUM_POINTS
from ..results import AnalysisReport, ToolError
from ._analysis import analyze, check_flag, find_run


def _spectrum_trimmed(
    profile: ImpedanceProfile, spectrum: bool
) -> tuple[ImpedanceProfile, list[str]]:
    """Leave out or thin the spectra of an impedance profile.

    Args:
        profile: The library's impedance profile.
        spectrum: Whether to keep the spectra, thinned to the cap.

    Returns:
        The trimmed profile and the notes that say what was left out.
    """
    count = len(profile.frequencies)
    if not spectrum:
        note = (
            "The impedance spectrum is left out; set spectrum to true for the "
            f"magnitude and phase at up to {MAX_SPECTRUM_POINTS} frequencies."
        )
        trimmed = dataclasses.replace(
            profile,
            frequencies=[],
            magnitude=[],
            phase=[],
            magnitude_mohm=None if profile.magnitude_mohm is None else [],
        )
        return trimmed, [note] * bool(count)
    if count <= MAX_SPECTRUM_POINTS:
        return profile, []
    picked = np.unique(np.linspace(0, count - 1, MAX_SPECTRUM_POINTS).round())
    picked = picked.astype(int).tolist()
    mohm = profile.magnitude_mohm
    trimmed = dataclasses.replace(
        profile,
        frequencies=[profile.frequencies[i] for i in picked],
        magnitude=[profile.magnitude[i] for i in picked],
        phase=[profile.phase[i] for i in picked],
        magnitude_mohm=None if mohm is None else [mohm[i] for i in picked],
    )
    note = (
        f"The spectrum is thinned to {len(picked)} of {count} frequencies, "
        "evenly spaced across the band."
    )
    return trimmed, [note]


def impedance(
    run_id: str, spectrum: bool = False
) -> AnalysisReport[ImpedanceProfile] | ToolError:
    """Measure membrane impedance and subthreshold resonance from a chirp.

    Use it on a current-clamp Chirp run such as the ``Frequency Response``
    protocol preset.  Impedance is the ratio of the voltage and current
    spectra over the chirp's band.  A resonance, an interior peak typical of
    Ih or slow K⁺ currents, is reported with its frequency and quality factor;
    a passive membrane has none, and its largest impedance is at the low end
    of the band.  If the chirp evokes spikes, only its longest spike-free part
    is analyzed, which covers part of the band.

    Args:
        run_id: ID of a current-clamp Chirp run.
        spectrum: Whether to also return the magnitude and phase at up to 100
            frequencies across the band.

    Returns:
        The resonance and the largest impedance, or why they could not be
        measured.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    error = check_flag(spectrum, "spectrum")
    if error is not None:
        return error
    profile = analyze(lambda: analyze_impedance(record.run), (FREQUENCY_RESPONSE,))
    if isinstance(profile, ToolError):
        return profile
    notes = list(record.summary.notes)
    if profile.analyzed_window is not None:
        notes.append(
            "The chirp evoked spikes, so only its longest spike-free "
            f"{profile.analyzed_window:.0f} ms is analyzed, which covers part of "
            "the band; lower the amplitude or add a hyperpolarizing dc_offset to "
            "analyze all of it."
        )
    profile, spectrum_notes = _spectrum_trimmed(profile, spectrum)
    return AnalysisReport(record.summary.run_id, profile, (*notes, *spectrum_notes))


def membrane_test(run_id: str) -> AnalysisReport[PassiveProperties] | ToolError:
    """Measure the passive membrane of a run's neuron, as with channel blockers.

    Every voltage-gated channel is removed, as TTX and TEA would block them,
    and a small hyperpolarizing step is applied from the leak reversal
    potential.  The result is the input resistance, time constant and
    capacitance of the passive membrane of the neuron as it was run, with any
    parameter overrides.  Any run of the neuron will do, in either clamp mode;
    ``passive_properties`` instead measures the full model's response to one
    of the run's own steps, voltage-gated currents included.  A leak channel
    the run's protocol blocked stays blocked.

    Args:
        run_id: ID of any run of the neuron.

    Returns:
        The passive properties; or an error when the neuron has no leak
        conductance to measure.
    """
    record = find_run(run_id)
    if isinstance(record, ToolError):
        return record
    neuron = record.run.neuron
    passive = [ch for ch in neuron.channels if not ch.gating_variables]
    blocked = ", ".join(
        ch.name for ch in passive if ch.name in record.summary.spec.blocked_channels
    )
    if not any(ch.g_max > 0 for ch in passive):
        remedy = (
            f"The run's protocol blocked {blocked}; run membrane_test on a run "
            "without that block."
            if blocked
            else "Run the neuron with a nonzero leak conductance."
        )
        return ToolError(
            "incompatible_run",
            f"The neuron of run {record.summary.run_id!r} has no leak "
            "conductance, so its input resistance is unbounded and the membrane "
            f"test has nothing to measure.  {remedy}",
        )
    notes = list(record.summary.notes)
    if blocked:
        notes.append(
            f"The run's protocol blocked {blocked}, and the test keeps that block."
        )
    return AnalysisReport(
        record.summary.run_id, run_membrane_test(neuron), tuple(notes)
    )
