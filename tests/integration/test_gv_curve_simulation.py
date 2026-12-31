"""Integration tests for neuroclamp.analysis.gv_curve against real HH simulations.

Runs a voltage-clamp multi-sweep protocol through the full simulation pipeline
and verifies that the derived G-V curve and Boltzmann fit are physiologically
plausible.  Unit tests with synthetic data live in tests/unit/test_gv_curve.py.
"""

import neuroclamp
from neuroclamp.analysis.gv_curve import analyze_gv
from neuroclamp.constants import STEP_PROTOCOL


def test_gv_curve_integration_hh_neuron(hh_model):
    """g-V curve from a real HH simulation has valid G/Gmax and Boltzmann fit.

    Runs a voltage-clamp multi-sweep protocol and derives the g-V curve with
    the reversal potential of the neuron's Na channel.  Verifies that G/Gmax
    values lie in [0, 1] and that the Boltzmann fit converges with a
    physiologically plausible V_half.
    """
    pre_ms, stim_ms = 5.0, 30.0
    min_v, max_v, step_v = -80.0, 60.0, 10.0

    protocol = neuroclamp.build_voltage_protocol(
        STEP_PROTOCOL,
        sampling_frequency=40_000,
        pre_stimulus_duration=pre_ms,
        stimulus_duration=stim_ms,
        post_stimulus_duration=5.0,
        holding_voltage=-65.0,
        min_stimulus=min_v,
        max_stimulus=max_v,
        stimulus_step=step_v,
    )

    results = neuroclamp.simulate_voltage_clamp(hh_model, protocol.stimulus)
    run = neuroclamp.ClampRun(neuron=hh_model, protocol=protocol, results=results)
    result = analyze_gv(run)

    assert result.channel == "Na"
    na = next(ch for ch in hh_model.channels if ch.name == "Na")
    assert result.reversal_potential == na.reversal_potential(hh_model)

    # Should have several valid points
    assert len(result.points) >= 3

    # G/Gmax must be in [0, 1]
    for pt in result.points:
        assert 0.0 <= pt.g_normalized <= 1.0 + 1e-9

    # Boltzmann fit should converge
    assert result.boltzmann.converged is True

    # V_half for HH Na activation is typically in the range -50 to 0 mV
    assert -70.0 <= result.boltzmann.v_half <= 20.0
