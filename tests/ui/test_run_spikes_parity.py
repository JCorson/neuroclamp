"""The UI's pooled spike summary agrees with ``analyze_run_aps``."""

import os

import pytest

from neuroclamp import (
    ClampRun,
    analyze_run_aps,
    build_protocol_from_preset,
    simulate_current_clamp,
    start_at_rest,
)
from neuroclamp.constants import CORTICAL_PYRAMIDAL, CURRENT_CLAMP, FI_CURVE
from neuroclamp.presets import NEURON_PRESETS

# Reflex's metaclass and instance guards both require a testing environment.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_run_spikes_parity.py::setup")
pytest.importorskip("reflex")

from neuroclamp_ui.state._analysis_format import (  # noqa: E402
    _compute_cc_multi_sweep_analysis,
)
from neuroclamp_ui.sweep import Sweep  # noqa: E402


def test_pooled_summary_matches_the_ui_summary() -> None:
    """The UI's formatted summary and spike rows equal the run analysis's values."""
    neuron = start_at_rest(NEURON_PRESETS[CORTICAL_PYRAMIDAL]())
    protocol = build_protocol_from_preset(FI_CURVE, CORTICAL_PYRAMIDAL)
    results = simulate_current_clamp(neuron, protocol.stimulus)
    run = ClampRun(neuron=neuron, protocol=protocol, results=results)

    sweeps = [
        Sweep.from_result(results[i], protocol.stimulus[i], f"{i}", "", CURRENT_CLAMP)
        for i in range(protocol.n_sweeps)
    ]
    levels = [level for level in protocol.step_levels if level is not None]
    ap_metrics, ap_summary, _, _, _ = _compute_cc_multi_sweep_analysis(
        sweeps,
        min_stimulus=min(levels),
        max_stimulus=max(levels),
        stimulus_step=levels[1] - levels[0],
        pre_stimulus_duration=protocol.stimulus_window_ms[0],
        stimulus_duration=protocol.stimulus_window_ms[1]
        - protocol.stimulus_window_ms[0],
    )

    result = analyze_run_aps(run)
    assert result.spike_count > 0
    assert len(ap_metrics) == result.spike_count
    assert ap_summary["spike_count"] == str(result.spike_count)
    assert result.mean_threshold_voltage is not None
    assert result.mean_peak_voltage is not None
    assert result.mean_rise_time is not None
    assert result.mean_half_width is not None
    assert result.mean_ahp_depth is not None
    assert (
        ap_summary["mean_threshold_voltage"] == f"{result.mean_threshold_voltage:.1f}"
    )
    assert ap_summary["mean_peak_voltage"] == f"{result.mean_peak_voltage:.1f}"
    assert ap_summary["mean_rise_time"] == f"{result.mean_rise_time:.2f}"
    assert ap_summary["mean_half_width"] == f"{result.mean_half_width:.2f}"
    assert ap_summary["mean_ahp_depth"] == f"{result.mean_ahp_depth:.1f}"
