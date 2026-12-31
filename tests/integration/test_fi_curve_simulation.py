"""Integration tests for neuroclamp.analysis.fi_curve against real HH simulations.

Runs batch current-clamp sweeps through the full simulation pipeline and verifies
F-I curve and rheobase properties against real HH dynamics.
Unit tests with synthetic traces live in tests/unit/test_fi_curve.py.
"""

import neuroclamp
from neuroclamp.analysis.fi_curve import estimate_rheobase
from neuroclamp.constants import STEP_PROTOCOL

_MAX_STEP = 20.0


def _run_fi_sweeps(hh_model):
    """Run a family of current steps and return its F-I analysis.

    Args:
        hh_model: Neuron instance to simulate.

    Returns:
        The FIAnalysisResult of steps from 0 to 20 µA/cm² in 5 µA/cm² steps.
    """
    protocol = neuroclamp.build_current_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=10.0,
        min_stimulus=0.0,
        max_stimulus=_MAX_STEP,
        stimulus_step=5.0,
    )
    results = neuroclamp.simulate_current_clamp(hh_model, protocol.stimulus)
    run = neuroclamp.ClampRun(neuron=hh_model, protocol=protocol, results=results)
    return neuroclamp.analyze_fi(run)


def test_fi_curve_integration_hh(hh_model):
    """F-I curve from real HH sweeps: firing rate increases with injected current.

    Runs a short batch of current clamp steps from subthreshold to suprathreshold
    and verifies that higher current steps produce higher mean firing rates.
    """
    fi = _run_fi_sweeps(hh_model)

    # Subthreshold step should produce no spikes
    assert fi.points[0].spike_count == 0

    # Among spiking steps, all mean firing rates should be positive.
    spiking_rates = [
        p.mean_firing_rate for p in fi.points if p.mean_firing_rate is not None
    ]
    for rate in spiking_rates:
        assert rate > 0.0

    # Mean firing rates should be non-decreasing as injected current increases
    # (points are sorted by current_step).
    assert all(
        spiking_rates[i] <= spiking_rates[i + 1] for i in range(len(spiking_rates) - 1)
    )

    # The highest current step should have the most spikes
    spike_counts = [p.spike_count for p in fi.points]
    assert spike_counts[-1] >= max(spike_counts[:-1])


def test_estimate_rheobase_integration_hh(hh_model):
    """estimate_rheobase on real HH sweeps falls in the tested current range.

    Runs sweeps from clearly subthreshold to clearly suprathreshold and verifies
    that the estimated rheobase is positive and lies within the tested range.
    """
    fi = _run_fi_sweeps(hh_model)
    estimate = estimate_rheobase(fi)
    rheobase = estimate.rheobase
    assert estimate.fires_spontaneously is False

    # At least one step must be suprathreshold for the HH model
    assert rheobase is not None

    # Rheobase must be positive (subthreshold at 0 µA/cm²)
    assert rheobase > 0.0

    # Rheobase must be within the tested range
    assert rheobase <= _MAX_STEP
