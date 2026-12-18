"""A simulated protocol: the neuron, the protocol and one result per sweep.

:class:`ClampRun` keeps the results of a run together with the
:class:`~neuroclamp.protocols.ClampProtocol` that produced them, so the
stimulus window and step level of each sweep travel with its trace.
"""

from dataclasses import dataclass

from .clamp_simulations import (
    ClampState,
    SimulationResult,
    simulate_current_clamp,
    simulate_voltage_clamp,
)
from .constants import CURRENT_CLAMP, SIM_SAMPLING_FREQ
from .neuron import Neuron
from .protocols.clamp_protocol import ClampProtocol


@dataclass(frozen=True, eq=False)
class ClampRun:
    """A protocol simulated on a neuron.

    Build one with :func:`simulate_protocol`.

    Attributes:
        neuron: The neuron that was simulated.
        protocol: The protocol that was applied.
        results: One result of shape ``(n_steps,)`` per sweep, in the order
            of ``protocol.step_levels``. :func:`simulate_protocol` makes them
            read-only.
        initial_state: The state the run started from; ``None`` when it
            started from the clamp mode's default.
    """

    neuron: Neuron
    protocol: ClampProtocol
    results: tuple[SimulationResult, ...]
    initial_state: ClampState | None = None

    def __post_init__(self) -> None:
        """Check that there is one result per sweep.

        Raises:
            ValueError: If the number of results differs from the number of
                sweeps in the protocol.
        """
        object.__setattr__(self, "results", tuple(self.results))
        if len(self.results) != self.protocol.n_sweeps:
            raise ValueError(
                f"{len(self.results)} results for a protocol of "
                f"{self.protocol.n_sweeps} sweeps"
            )

    @property
    def n_sweeps(self) -> int:
        """Number of sweeps in the run."""
        return len(self.results)


def simulate_protocol(
    neuron: Neuron,
    protocol: ClampProtocol,
    *,
    initial_state: ClampState | None = None,
    max_threads: int | None = None,
) -> ClampRun:
    """Simulate a protocol on a neuron in the protocol's clamp mode.

    Gives the same results as :func:`~neuroclamp.simulate_current_clamp` or
    :func:`~neuroclamp.simulate_voltage_clamp` on ``protocol.stimulus``.

    Args:
        neuron: The neuron to simulate.
        protocol: The protocol to apply. It must be sampled at
            ``SIM_SAMPLING_FREQ``, the rate the simulator integrates at, so
            that its sample times match the simulated time axis.
        initial_state: State to start every sweep from; ``None`` uses the
            clamp mode's default.
        max_threads: Maximum number of threads that simulate sweeps in
            parallel; ``None`` uses one thread per CPU core.

    Returns:
        The run, with one result per sweep.

    Raises:
        ValueError: If the protocol is not sampled at ``SIM_SAMPLING_FREQ``,
            or the simulator rejects the stimulus or initial state.
    """
    if protocol.sampling_frequency != SIM_SAMPLING_FREQ:
        raise ValueError(
            f"protocol is sampled at {protocol.sampling_frequency} Hz; "
            f"simulate_protocol needs SIM_SAMPLING_FREQ ({SIM_SAMPLING_FREQ} Hz)"
        )
    simulate = (
        simulate_current_clamp
        if protocol.clamp_mode == CURRENT_CLAMP
        else simulate_voltage_clamp
    )
    family = simulate(
        neuron,
        protocol.stimulus,
        initial_state=initial_state,
        max_threads=max_threads,
    )
    family.setflags(write=False)
    return ClampRun(
        neuron=neuron,
        protocol=protocol,
        results=tuple(family),
        initial_state=initial_state,
    )
