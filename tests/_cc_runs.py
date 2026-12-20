"""Hand-built current-clamp runs for analysis tests that run no simulation."""

from collections.abc import Sequence
from typing import cast

import numpy as np

from neuroclamp import (
    ClampProtocol,
    ClampRun,
    Neuron,
    SimulationResult,
    build_current_protocol,
)
from neuroclamp.presets import make_squid_giant_axon


def make_cc_step_protocol(
    min_stimulus: float,
    max_stimulus: float,
    stimulus_step: float,
    stimulus_duration: float = 80.0,
) -> ClampProtocol:
    """Build a family of current steps of 200 ms with a step from 10 ms.

    Args:
        min_stimulus: Step amplitude of the first sweep (µA/cm²).
        max_stimulus: Step amplitude of the last sweep (µA/cm²).
        stimulus_step: Spacing between amplitudes (µA/cm²).
        stimulus_duration: Duration of the step (ms).

    Returns:
        The protocol.
    """
    return build_current_protocol(
        "Step",
        pre_stimulus_duration=10.0,
        stimulus_duration=stimulus_duration,
        post_stimulus_duration=190.0 - stimulus_duration,
        min_stimulus=min_stimulus,
        max_stimulus=max_stimulus,
        stimulus_step=stimulus_step,
    )


def make_cc_run(
    protocol: ClampProtocol,
    spikes: Sequence[Sequence[float]],
    neuron: Neuron | None = None,
) -> ClampRun:
    """Wrap a protocol in a run whose sweeps have triangular spikes.

    Each spike is a 2 ms triangle from -70 mV up to +30 mV at its peak time,
    on a resting voltage of -65 mV.

    Args:
        protocol: The protocol the run is of.
        spikes: Peak times in ms of the spikes of each sweep, one entry per
            sweep of the protocol.
        neuron: The neuron of the run; the squid giant axon when ``None``.

    Returns:
        A run with ``"time"``, ``"voltage"`` and ``"Itotal"`` result fields.
    """
    time = protocol.time_ms
    results = np.zeros(
        (protocol.n_sweeps, len(time)),
        dtype=[("time", "f8"), ("voltage", "f8"), ("Itotal", "f8")],
    )
    results["time"] = time
    results["voltage"] = -65.0
    for row, peaks in zip(results, spikes, strict=True):
        for t_peak in peaks:
            mask = np.abs(time - t_peak) < 1.0
            row["voltage"][mask] = -70.0 + (1.0 - np.abs(time[mask] - t_peak)) * 100.0
    return ClampRun(
        neuron=make_squid_giant_axon() if neuron is None else neuron,
        protocol=protocol,
        results=cast("SimulationResult", results),
    )
