"""In-process store of finished simulation runs, looked up by run ID.

The tools return compact summaries; the traces stay here so that later tools
can analyze them.  The store is bounded in both runs and memory, and drops the
oldest run first.
"""

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from neuroclamp import Neuron, SimulationResult

from .results import RunSummary

#: Runs a registry keeps by default.
DEFAULT_MAX_RUNS: int = 32

#: Bytes of stimulus and trace data a registry keeps by default.
DEFAULT_MAX_BYTES: int = 1024**3


@dataclass(frozen=True, eq=False)
class RunRecord:
    """A stored run.

    Attributes:
        neuron: The neuron as simulated.
        stimulus: Command array of shape ``(n_sweeps, n_samples)``.
        results: One structured array per sweep.
        summary: The summary returned to the caller, including the run ID.
    """

    neuron: Neuron
    stimulus: np.ndarray
    results: tuple[SimulationResult, ...]
    summary: RunSummary

    @property
    def nbytes(self) -> int:
        """Bytes held by the stimulus and trace arrays."""
        return self.stimulus.nbytes + sum(result.nbytes for result in self.results)


class RunRegistry:
    """A bounded, thread-safe, first-in first-out store of runs."""

    def __init__(
        self, max_runs: int = DEFAULT_MAX_RUNS, max_bytes: int = DEFAULT_MAX_BYTES
    ) -> None:
        """Create an empty registry.

        Args:
            max_runs: Largest number of runs kept.
            max_bytes: Data size above which old runs are dropped.  The newest
                run is kept even when it alone is larger.

        Raises:
            ValueError: If either limit is less than 1.
        """
        if max_runs < 1 or max_bytes < 1:
            raise ValueError("max_runs and max_bytes must be at least 1")
        self._max_runs = max_runs
        self._max_bytes = max_bytes
        self._records: OrderedDict[str, RunRecord] = OrderedDict()
        self._lock = threading.Lock()

    def new_run_id(self) -> str:
        """Return a short random ID that no stored run uses.

        Random IDs do not repeat those of an earlier process, so a stale ID is
        reported as unknown instead of naming a different run.

        Returns:
            Eight hexadecimal characters.
        """
        with self._lock:
            while (run_id := uuid.uuid4().hex[:8]) in self._records:
                pass
        return run_id

    def add(self, record: RunRecord) -> None:
        """Store a run, dropping the oldest ones that no longer fit.

        Args:
            record: The run, stored under ``record.summary.run_id``.
        """
        with self._lock:
            self._records[record.summary.run_id] = record
            total = sum(stored.nbytes for stored in self._records.values())
            while len(self._records) > 1 and (
                len(self._records) > self._max_runs or total > self._max_bytes
            ):
                total -= self._records.popitem(last=False)[1].nbytes

    def get(self, run_id: str) -> RunRecord | None:
        """Look up a run.

        Args:
            run_id: ID from a run summary.

        Returns:
            The stored run, or ``None`` if it is unknown or was dropped.
        """
        with self._lock:
            return self._records.get(run_id)

    def ids(self) -> tuple[str, ...]:
        """List the stored run IDs.

        Returns:
            IDs from oldest to newest.
        """
        with self._lock:
            return tuple(self._records)

    def clear(self) -> None:
        """Drop every run."""
        with self._lock:
            self._records.clear()


_DEFAULT_REGISTRY = RunRegistry()


def default_registry() -> RunRegistry:
    """Return the registry that the simulation tools store runs in.

    Returns:
        The process-wide registry.
    """
    return _DEFAULT_REGISTRY
