"""The UI's spike summary of a simulated F-I family shows the run's metrics."""

import os

import pytest

from neuroclamp import (
    ClampRun,
    analyze_run_aps,
    build_protocol_from_preset,
    simulate_current_clamp,
    starting_state,
)
from neuroclamp.constants import CORTICAL_PYRAMIDAL, FI_CURVE
from neuroclamp.presets import NEURON_PRESETS

# Reflex's metaclass and instance guards both require a testing environment.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_run_spikes_parity.py::setup")
pytest.importorskip("reflex")

from neuroclamp_ui.state._analysis_format import (  # noqa: E402
    _compute_cc_multi_sweep_analysis,
)


def test_simulated_family_summary_formats_the_run_metrics() -> None:
    """A simulated F-I family's summary and spike rows show its pooled metrics."""
    neuron = NEURON_PRESETS[CORTICAL_PYRAMIDAL]()
    protocol = build_protocol_from_preset(FI_CURVE, CORTICAL_PYRAMIDAL)
    results = simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=starting_state(neuron)
    )
    run = ClampRun(neuron=neuron, protocol=protocol, results=results)

    data = _compute_cc_multi_sweep_analysis(run)
    ap_metrics, ap_summary = data.ap_metrics, data.ap_summary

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
