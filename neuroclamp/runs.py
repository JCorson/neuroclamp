"""Clamp runs: a protocol kept together with the neuron and results of running it."""

from dataclasses import dataclass
from typing import cast

import numpy as np

from .clamp_simulations import ClampState, SimulationResult
from .constants import SIM_SAMPLING_FREQ
from .neuron import Neuron
from .protocols.clamp_protocol import ClampProtocol

# Largest difference, as a fraction of the sampling interval, allowed between a
# protocol's sample times and the "time" field of its results. The simulator
# and the protocol build their time axes with the same function, so fresh
# results match exactly; the tolerance absorbs the rounding of a time field that
# has been stored or converted. A different sampling frequency moves the
# samples by a large fraction of an interval within the first few samples.
_TIME_TOLERANCE_INTERVALS = 1e-6


@dataclass(frozen=True, eq=False, kw_only=True)
class ClampRun:
    """A protocol together with the neuron it ran on and its results.

    Build one by running ``protocol.stimulus`` with
    :func:`~neuroclamp.simulate_current_clamp` or
    :func:`~neuroclamp.simulate_voltage_clamp` and passing the result::

        protocol = neuroclamp.build_current_protocol(
            "Step", min_stimulus=0.0, max_stimulus=20.0, stimulus_step=5.0
        )
        results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
        run = neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)

    The record checks that the results have the protocol's sweeps, samples and
    time axis, so the protocol's windows in ms and its step levels apply to
    ``results``. It does not check the clamp mode or the neuron the results
    came from.

    Attributes:
        neuron: The neuron that was simulated.
        protocol: The protocol whose stimulus was simulated.
        results: Read-only copy of the results, of shape
            ``(n_sweeps, n_samples)``, with ``results[i]`` the result of sweep
            ``i`` of the protocol. A single-sweep result, of shape
            ``(n_samples,)``, is stored as one row.
        initial_state: The state the simulation started from, or ``None`` if
            it started from the clamp mode's default.
    """

    neuron: Neuron
    protocol: ClampProtocol
    results: SimulationResult
    initial_state: ClampState | None = None

    def __post_init__(self) -> None:
        """Check that the results belong to the protocol and store a read-only copy.

        Raises:
            ValueError: If ``results`` is not a simulation result, does not
                have one sweep per protocol sweep or one sample per stimulus
                sample, or was not sampled at the protocol's sampling
                frequency.
        """
        results = np.array(self.results)
        names = results.dtype.names
        if names is None or "time" not in names:
            raise ValueError(
                "results must be a simulation result with a 'time' field, as "
                "returned by simulate_current_clamp or simulate_voltage_clamp."
            )
        if results.ndim == 1:
            results = results[np.newaxis]
        elif results.ndim != 2:
            raise ValueError(
                f"results must have 1 or 2 dimensions, not shape {results.shape}."
            )

        n_sweeps = self.protocol.n_sweeps
        if results.shape[0] != n_sweeps:
            raise ValueError(
                f"{results.shape[0]} result sweep(s) for a protocol of {n_sweeps} "
                "sweep(s); a 1-D result counts as one sweep."
            )
        n_samples = self.protocol.stimulus.shape[1]
        if results.shape[1] != n_samples:
            raise ValueError(
                f"results have {results.shape[1]} samples per sweep; the "
                f"protocol's stimulus has {n_samples}."
            )

        interval_ms = 1000.0 / self.protocol.sampling_frequency
        if not np.allclose(
            results["time"],
            self.protocol.time_ms,
            rtol=0.0,
            atol=_TIME_TOLERANCE_INTERVALS * interval_ms,
        ):
            raise ValueError(
                "The results' time axis does not match the protocol's, sampled "
                f"at {self.protocol.sampling_frequency:g} Hz. Build the protocol "
                f"at the simulator's sampling frequency, {SIM_SAMPLING_FREQ:g} Hz, "
                "and simulate its stimulus."
            )

        results.setflags(write=False)
        object.__setattr__(self, "results", cast("SimulationResult", results))
