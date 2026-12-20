"""Hand-built voltage-clamp runs for analysis tests that run no simulation."""

from collections.abc import Callable
from typing import cast

import numpy as np

from neuroclamp import ClampProtocol, ClampRun, Neuron, SimulationResult
from neuroclamp.presets import make_squid_giant_axon


def make_vc_run(
    protocol: ClampProtocol,
    current: Callable[[np.ndarray, float], np.ndarray] | None = None,
    neuron: Neuron | None = None,
) -> ClampRun:
    """Wrap a protocol in a run whose results hold a chosen total current.

    Args:
        protocol: The protocol the run is of.
        current: Function of the time axis in ms and a sweep's step level that
            gives the sweep's total current in µA/cm²; zero current when
            ``None``. A sweep without a step level is passed ``nan``.
        neuron: The neuron of the run; the squid giant axon when ``None``.

    Returns:
        A run with ``"time"`` and ``"Itotal"`` result fields.
    """
    n_sweeps, n_samples = protocol.stimulus.shape
    results = np.zeros((n_sweeps, n_samples), dtype=[("time", "f8"), ("Itotal", "f8")])
    time = protocol.time_ms
    results["time"] = time
    if current is not None:
        for i, level in enumerate(protocol.step_levels):
            results["Itotal"][i] = current(time, np.nan if level is None else level)
    return ClampRun(
        neuron=make_squid_giant_axon() if neuron is None else neuron,
        protocol=protocol,
        results=cast("SimulationResult", results),
    )
