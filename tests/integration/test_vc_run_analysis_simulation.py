"""The run-level voltage-clamp analyses against the same analyses built by hand.

For the squid axon's voltage-clamp protocol presets, the windows, levels and
E_Na that the analyses take from a run must give the values that come from
building them out of the protocol's parameters: the step levels spaced from the
minimum to the maximum, the window from the pre-stimulus duration to the end of
the stimulus, and E_Na from the first gated Na⁺ channel.
"""

import dataclasses

import numpy as np
import pytest

import neuroclamp
from neuroclamp import ClampRun, Neuron
from neuroclamp.analysis.gv_curve import _gv_from_iv
from neuroclamp.analysis.inactivation import _inactivation_from_iv
from neuroclamp.analysis.iv_curve import IVAnalysisResult, compute_iv_point
from neuroclamp.analysis.tau_v import TauVAnalysisResult, compute_tau_v_point
from neuroclamp.channels import carries_sodium
from neuroclamp.constants import (
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    SQUID_GIANT_AXON,
    STEADY_STATE_INACTIVATION,
)
from neuroclamp.presets import (
    NEURON_PRESETS,
    PROTOCOL_CHANNEL_BLOCKS,
    resolve_protocol_preset,
)


def _squid_run(preset: str) -> ClampRun:
    """Simulate a squid-axon protocol preset, with its channel blocks applied.

    Args:
        preset: Voltage-clamp protocol preset name.

    Returns:
        The run.
    """
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    block = PROTOCOL_CHANNEL_BLOCKS.get(preset)
    if block is not None:
        blocked = block(neuron)
        neuron = dataclasses.replace(
            neuron,
            channels=tuple(
                dataclasses.replace(ch, g_max=0.0) if ch.name in blocked else ch
                for ch in neuron.channels
            ),
        )
    protocol = neuroclamp.build_protocol_from_preset(preset, SQUID_GIANT_AXON)
    results = neuroclamp.simulate_voltage_clamp(neuron, protocol.stimulus)
    return ClampRun(neuron=neuron, protocol=protocol, results=results)


def _hand_built_inputs(run: ClampRun, preset: str) -> tuple[list[float], float, float]:
    """Build the levels and window from the preset's parameters.

    Args:
        run: The run of the preset.
        preset: Voltage-clamp protocol preset name.

    Returns:
        The step levels, and the start and end of the stimulus window in ms.
    """
    params = resolve_protocol_preset(preset, SQUID_GIANT_AXON)
    lo, hi, step = (
        params["min_stimulus"],
        params["max_stimulus"],
        params["stimulus_step"],
    )
    levels = list(np.linspace(lo, hi, round((hi - lo) / step) + 1))
    start = params["pre_stimulus_duration"]
    end = start + params["stimulus_duration"]
    assert run.protocol.stimulus_window_ms == (start, end)
    return levels, start, end


def _hand_built_iv(run: ClampRun, preset: str) -> IVAnalysisResult:
    """Measure the I-V points from hand-built levels and window.

    Args:
        run: The run of the preset.
        preset: Voltage-clamp protocol preset name.

    Returns:
        The I-V points, sorted by level.
    """
    levels, start, end = _hand_built_inputs(run, preset)
    time = run.results["time"][0]
    points = [
        compute_iv_point(time, run.results["Itotal"][i], v, start, end)
        for i, v in enumerate(levels)
    ]
    points.sort(key=lambda p: p.voltage_step)
    return IVAnalysisResult(points=points)


def _first_gated_sodium_reversal(neuron: Neuron) -> float:
    """Return the reversal potential of the first gated Na⁺ channel.

    Args:
        neuron: The neuron whose channels are examined.

    Returns:
        E_Na in mV.
    """
    channel = next(
        ch for ch in neuron.channels if carries_sodium(ch) and ch.gating_variables
    )
    return channel.reversal_potential(neuron)


@pytest.mark.parametrize("preset", [IV_CURVE, NA_CHANNEL_ACTIVATION])
def test_step_analyses_match_hand_built_inputs(preset: str) -> None:
    """The I-V, G-V and τ-V of a Step run match the hand-built analyses.

    Args:
        preset: Voltage-clamp Step protocol preset name.
    """
    run = _squid_run(preset)
    expected_iv = _hand_built_iv(run, preset)

    assert neuroclamp.analyze_iv(run) == expected_iv

    gv = neuroclamp.analyze_gv(run)
    expected_gv = _gv_from_iv(expected_iv, _first_gated_sodium_reversal(run.neuron))
    assert gv.channel == "Na"
    assert gv.reversal_potential == pytest.approx(expected_gv.reversal_potential)
    assert gv.points == expected_gv.points
    assert gv.boltzmann == expected_gv.boltzmann

    levels, start, end = _hand_built_inputs(run, preset)
    time = run.results["time"][0]
    expected_tau = TauVAnalysisResult(
        points=sorted(
            (
                compute_tau_v_point(time, run.results["Itotal"][i], v, start, end)
                for i, v in enumerate(levels)
            ),
            key=lambda p: p.voltage_step,
        )
    )
    assert neuroclamp.analyze_tau_v(run) == expected_tau


def test_inactivation_matches_hand_built_inputs() -> None:
    """The h∞ curve of an Inactivation run matches the hand-built analysis."""
    run = _squid_run(STEADY_STATE_INACTIVATION)

    result = neuroclamp.analyze_inactivation(run)

    expected = _inactivation_from_iv(_hand_built_iv(run, STEADY_STATE_INACTIVATION))
    assert result == expected
    assert result.boltzmann.converged
