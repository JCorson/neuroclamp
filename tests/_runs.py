"""Build hand-made runs for analysis tests, without simulating."""

from collections.abc import Sequence
from typing import cast

import numpy as np

from neuroclamp import ClampProtocol, ClampRun, Neuron, SimulationResult


def run_with_spikes(
    neuron: Neuron,
    protocol: ClampProtocol,
    spikes: Sequence[Sequence[float]] | None = None,
    voltages: Sequence[np.ndarray] | None = None,
) -> ClampRun:
    """Build a run whose sweeps have triangular spikes at chosen times.

    Each spike is a 2 ms triangle from -70 mV up to +30 mV at its peak time,
    written over the sweep's voltage.

    Args:
        neuron: The neuron to record in the run.
        protocol: The protocol the run used.
        spikes: Peak times in ms of the spikes of each sweep, or ``None`` for
            no spikes.
        voltages: The voltage of each sweep before spikes are added, sampled
            at ``protocol.time_ms``, or ``None`` for a flat -65 mV.

    Returns:
        The run, with ``"time"``, ``"voltage"`` and ``"Itotal"`` results.
    """
    time = protocol.time_ms
    results = np.zeros(
        (protocol.n_sweeps, len(time)),
        dtype=[("time", "f8"), ("voltage", "f8"), ("Itotal", "f8")],
    )
    results["time"] = time
    results["voltage"] = -65.0 if voltages is None else np.asarray(voltages)
    for row, peaks in zip(results, spikes or []):
        for t_peak in peaks:
            mask = np.abs(time - t_peak) < 1.0
            row["voltage"][mask] = -70.0 + (1.0 - np.abs(time[mask] - t_peak)) * 100.0
    return ClampRun(
        neuron=neuron,
        protocol=protocol,
        results=cast("SimulationResult", results),
    )
