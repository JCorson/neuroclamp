"""I-V curve analysis of voltage-clamp Step runs.

Extracts peak (inward and outward) and steady-state currents from each voltage
step of a voltage-clamp Step run and assembles them into an
:class:`IVAnalysisResult`.

Data classes:
    IVPoint: Per-step current measurement record.
    IVAnalysisResult: Aggregated I-V analysis output.
"""

import dataclasses

import numpy as np

from neuroclamp.analysis._run_checks import (
    require_protocol,
    require_step_length,
    require_sweeps,
    step_levels,
)
from neuroclamp.analysis._units import MV, UA_PER_CM2
from neuroclamp.protocols import InactivationProtocol, VoltageStepProtocol
from neuroclamp.runs import ClampRun


@dataclasses.dataclass(frozen=True)
class IVPoint:
    """Current measurements for a single voltage step in an I-V protocol.

    Attributes:
        voltage_step: Command voltage applied during the step (mV).
        peak_inward_current: Most negative (inward) current during the step
            (µA/cm²).
        peak_outward_current: Most positive (outward) current during the step
            (µA/cm²).
        steady_state_current: Mean current over the last 10% of the stimulus
            window (µA/cm²).
    """

    voltage_step: float = dataclasses.field(metadata=MV)
    peak_inward_current: float = dataclasses.field(metadata=UA_PER_CM2)
    peak_outward_current: float = dataclasses.field(metadata=UA_PER_CM2)
    steady_state_current: float = dataclasses.field(metadata=UA_PER_CM2)


@dataclasses.dataclass(frozen=True)
class IVAnalysisResult:
    """Complete I-V analysis from a multi-sweep voltage clamp simulation.

    Points are stored in ascending order of voltage step.  The convenience
    properties ``voltage_steps``, ``peak_inward_currents``,
    ``peak_outward_currents``, and ``steady_state_currents`` extract the
    corresponding field from each point on demand.

    Attributes:
        points: Per-step measurements, one entry per voltage step, sorted by
            ascending voltage.
    """

    points: list[IVPoint]

    @property
    def voltage_steps(self) -> list[float]:
        """Command voltages in mV, sorted ascending."""
        return [p.voltage_step for p in self.points]

    @property
    def peak_inward_currents(self) -> list[float]:
        """Most negative current at each step (µA/cm²)."""
        return [p.peak_inward_current for p in self.points]

    @property
    def peak_outward_currents(self) -> list[float]:
        """Most positive current at each step (µA/cm²)."""
        return [p.peak_outward_current for p in self.points]

    @property
    def steady_state_currents(self) -> list[float]:
        """Steady-state current at each step (µA/cm²)."""
        return [p.steady_state_current for p in self.points]


def compute_iv_point(
    time: np.ndarray,
    current: np.ndarray,
    voltage_step: float,
    stim_start_ms: float,
    stim_end_ms: float,
) -> IVPoint:
    """Compute I-V metrics for a single voltage step sweep.

    The stimulus window is identified using the provided timing boundaries.
    Peak inward current is the minimum (most negative) value in the window;
    peak outward current is the maximum (most positive) value.  Steady-state
    current is the mean of the last 10% of the stimulus window.

    Args:
        time: Time axis array in ms.
        current: Total ionic current array in µA/cm², same length as ``time``.
        voltage_step: Command voltage applied during the step (mV).
        stim_start_ms: Start of the stimulus window in ms.
        stim_end_ms: End of the stimulus window in ms.

    Returns:
        An :class:`IVPoint` with peak inward, peak outward, and steady-state
        current measurements for this voltage step.
    """
    i_start = int(np.searchsorted(time, stim_start_ms))
    i_end = int(np.searchsorted(time, stim_end_ms))
    window = current[i_start:i_end]

    if len(window) == 0:
        return IVPoint(
            voltage_step=voltage_step,
            peak_inward_current=0.0,
            peak_outward_current=0.0,
            steady_state_current=0.0,
        )

    peak_inward = float(np.min(window))
    peak_outward = float(np.max(window))

    n_ss = max(1, len(window) // 10)
    steady_state = float(np.mean(window[-n_ss:]))

    return IVPoint(
        voltage_step=voltage_step,
        peak_inward_current=peak_inward,
        peak_outward_current=peak_outward,
        steady_state_current=steady_state,
    )


def _iv_points(run: ClampRun) -> IVAnalysisResult:
    """Measure every sweep of a stepped voltage-clamp run in its stimulus window.

    Shared by :func:`analyze_iv` and the analyses built on its points, which
    check the run first.

    Args:
        run: A run of a stepped voltage-clamp protocol.

    Returns:
        An :class:`IVAnalysisResult` with one point per sweep, at the sweep's
        level, sorted by level.
    """
    start, end = run.protocol.stimulus_window_ms
    time = run.results["time"][0]
    currents = run.results["Itotal"]
    points = [
        compute_iv_point(time, currents[i], level, start, end)
        for i, level in enumerate(step_levels(run))
    ]
    points.sort(key=lambda p: p.voltage_step)
    return IVAnalysisResult(points=points)


def _check_step_run(run: ClampRun, analysis: str) -> None:
    """Check that a run suits an analysis of a voltage-step family.

    Args:
        run: The run to check.
        analysis: The analysis, as the subject of the message (for example
            ``"An I-V curve"``).

    Raises:
        ValueError: If the run is not a voltage-clamp Step run, has fewer than
            two sweeps, or has a stimulus shorter than 1 ms.
    """
    if isinstance(run.protocol, InactivationProtocol):
        raise ValueError(
            f"{analysis} needs a Voltage Clamp Step run, not an Inactivation "
            "run, whose swept voltage is the conditioning prepulse. Use "
            "analyze_inactivation."
        )
    require_protocol(run, VoltageStepProtocol, analysis)
    require_sweeps(run, 2, analysis)
    require_step_length(run, analysis)


def analyze_iv(run: ClampRun) -> IVAnalysisResult:
    """Compute the I-V curve of a voltage-clamp Step run.

    Calls :func:`compute_iv_point` on each sweep's total current
    (``"Itotal"``) in the protocol's stimulus window, at the sweep's step
    level, and sorts the points by voltage. The run must hold voltage-clamp
    results; :class:`~neuroclamp.ClampRun` does not check the clamp mode the
    results came from.

    Args:
        run: A voltage-clamp Step run of at least two sweeps.

    Returns:
        An :class:`IVAnalysisResult` with per-step measurements sorted by
        voltage.

    Raises:
        ValueError: If the run is not a voltage-clamp Step run (an
            Inactivation run is measured by
            :func:`~neuroclamp.analysis.inactivation.analyze_inactivation`),
            has fewer than two sweeps, or has a stimulus shorter than 1 ms.
    """
    _check_step_run(run, "An I-V curve")
    return _iv_points(run)
