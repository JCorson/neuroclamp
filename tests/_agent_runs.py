"""Shared helper: store a synthetic run for the agent analysis tools.

The helper builds a run record from given traces, without simulating, so that
tests of the tools' validation and adapters run in microseconds.
"""

from collections.abc import Sequence
from typing import cast

import numpy as np

from neuroclamp import Neuron, SimulationResult
from neuroclamp.constants import CURRENT_CLAMP
from neuroclamp_agent import RunRecord, RunSummary, default_registry
from neuroclamp_agent.results import RunSpec, SweepSummary

#: Sample interval of the synthetic traces in ms.
DT_MS = 0.025


def store_run(
    voltages: Sequence[np.ndarray],
    *,
    clamp_mode: str = CURRENT_CLAMP,
    protocol_type: str = "Step",
    levels: Sequence[float | None] | None = None,
    currents: Sequence[np.ndarray] | None = None,
    spike_counts: Sequence[int | None] | None = None,
    params: dict[str, float] | None = None,
    neuron: Neuron | None = None,
    run_id: str = "synthetic",
) -> str:
    """Store a run with the given traces in the default registry.

    Args:
        voltages: Membrane voltage of each sweep in mV, all the same length.
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        protocol_type: Waveform type.
        levels: Step level of each sweep; ``None`` entries by default.
        currents: Total ionic current of each sweep in µA/cm²; zeros by
            default.
        spike_counts: Spike count of each sweep; 0 in current clamp and
            ``None`` in voltage clamp by default.
        params: Builder values that replace the defaults (10 ms before, 100 ms
            of stimulus, 20 ms after).
        neuron: The neuron; a default :class:`Neuron` when left out.
        run_id: ID to store the run under.

    Returns:
        The run ID.
    """
    count = len(voltages)
    samples = len(voltages[0])
    current_clamp = clamp_mode == CURRENT_CLAMP
    levels = [None] * count if levels is None else list(levels)
    currents = [np.zeros(samples)] * count if currents is None else list(currents)
    if spike_counts is None:
        spike_counts = [0 if current_clamp else None] * count
    protocol_params = {
        "pre_stimulus_duration": 10.0,
        "stimulus_duration": 100.0,
        "post_stimulus_duration": 20.0,
        "start_frequency": 1.0,
        "end_frequency": 100.0,
        "test_pulse_voltage": 0.0,
    }
    protocol_params.update(params or {})

    dtype = np.dtype([("time", float), ("voltage", float), ("Itotal", float)])
    results = []
    for voltage, current in zip(voltages, currents):
        result = np.empty(samples, dtype=dtype)
        result["time"] = np.arange(samples) * DT_MS
        result["voltage"] = voltage
        result["Itotal"] = current
        results.append(result)

    stimulus = np.zeros((count, samples))
    for index, level in enumerate(levels):
        if level is not None:
            stimulus[index] = level
    spec = RunSpec(
        clamp_mode=clamp_mode,
        neuron_preset="synthetic",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type=protocol_type,
        protocol_params=protocol_params,
        blocked_channels=(),
        noise_seed=None,
        sampling_frequency_hz=1000.0 / DT_MS,
        initial_voltage_mv=-65.0,
        initial_ca_i_mm=None,
        neuroclamp_version="0",
    )
    sweeps = tuple(
        SweepSummary(
            index=index,
            stimulus=level,
            spike_count=spikes,
            v_min_mv=float(np.min(voltage)),
            v_max_mv=float(np.max(voltage)),
            i_total_min_ua_per_cm2=None if current_clamp else 0.0,
            i_total_max_ua_per_cm2=None if current_clamp else 0.0,
        )
        for index, (level, spikes, voltage) in enumerate(
            zip(levels, spike_counts, voltages)
        )
    )
    summary = RunSummary(run_id, count, samples * DT_MS, sweeps, spec, ())
    traces = cast("tuple[SimulationResult, ...]", tuple(results))
    record = RunRecord(neuron or Neuron(), stimulus, traces, summary)
    default_registry().add(record)
    return run_id
