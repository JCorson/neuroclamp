"""Run-level F-I, rheobase and hyperpolarization analyses on simulated presets.

The reference for each run is what callers computed before the analyses took a
run: the stimulus window rebuilt from the protocol preset's durations, the step
levels rebuilt from its range, and each sweep scored on its own.
"""

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    FIAnalysisResult,
    HyperpolarizationAnalysisResult,
    analyze_aps,
    analyze_fi,
    analyze_hyperpolarization,
    analyze_run_aps,
    build_protocol_from_preset,
    compute_fi_point,
    compute_sag_point,
    estimate_fi_slope,
    estimate_rheobase,
    resolve_protocol_preset,
    simulate_current_clamp,
    starting_state,
    to_jsonable,
)
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
    PURKINJE,
    SQUID_GIANT_AXON,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.presets import NEURON_PRESETS

_REGULAR_PRESETS = [SQUID_GIANT_AXON, CORTICAL_PYRAMIDAL, THALAMIC_RELAY]


def _simulate_preset_run(
    neuron_preset: str, protocol_preset: str, **overrides: float
) -> ClampRun:
    """Simulate a neuron preset at rest under a protocol preset into a run.

    Args:
        neuron_preset: Key in ``NEURON_PRESETS``.
        protocol_preset: Key in ``PROTOCOL_PRESETS``.
        **overrides: Protocol parameters that replace the preset's own.

    Returns:
        The run.
    """
    neuron = NEURON_PRESETS[neuron_preset]()
    protocol = build_protocol_from_preset(protocol_preset, neuron_preset, **overrides)
    results = simulate_current_clamp(
        neuron, protocol.stimulus, initial_state=starting_state(neuron)
    )
    return ClampRun(neuron=neuron, protocol=protocol, results=results)


def _rebuilt_window_and_levels(
    neuron_preset: str, protocol_preset: str
) -> tuple[float, float, list[float]]:
    """Rebuild a preset's stimulus window and step levels from its parameters.

    Args:
        neuron_preset: Key in ``NEURON_PRESETS``.
        protocol_preset: Key in ``PROTOCOL_PRESETS``.

    Returns:
        The window start and end (ms) and the step amplitude of each sweep.
    """
    params = resolve_protocol_preset(protocol_preset, neuron_preset)
    start = params["pre_stimulus_duration"]
    end = start + params["stimulus_duration"]
    low, high, step = (
        params["min_stimulus"],
        params["max_stimulus"],
        params["stimulus_step"],
    )
    levels = np.linspace(low, high, round((high - low) / step) + 1)
    return start, end, [float(level) for level in levels]


@pytest.fixture(scope="module")
def fi_runs() -> dict[str, ClampRun]:
    """Simulate the F-I Curve run of each preset once per module.

    Returns:
        Mapping from neuron preset to its run.
    """
    return {
        name: _simulate_preset_run(name, FI_CURVE)
        for name in [*_REGULAR_PRESETS, PURKINJE]
    }


@pytest.fixture(scope="module")
def hyperpolarization_runs() -> dict[str, ClampRun]:
    """Simulate the Hyperpolarization Steps run of each preset once per module.

    Returns:
        Mapping from neuron preset to its run.
    """
    return {
        name: _simulate_preset_run(name, HYPERPOLARIZATION_STEPS)
        for name in _REGULAR_PRESETS
    }


@pytest.mark.parametrize("neuron_preset", _REGULAR_PRESETS)
def test_run_fi_matches_the_rebuilt_window_and_levels(
    neuron_preset: str, fi_runs: dict[str, ClampRun]
) -> None:
    """The run-level F-I curve equals scoring each sweep with rebuilt timing.

    Args:
        neuron_preset: The neuron preset under test.
        fi_runs: The simulated F-I runs.
    """
    run = fi_runs[neuron_preset]
    start, end, levels = _rebuilt_window_and_levels(neuron_preset, FI_CURVE)
    time, voltage = run.results["time"], run.results["voltage"]
    reference = FIAnalysisResult(
        points=sorted(
            (
                compute_fi_point(analyze_aps(time[i], voltage[i]), level, start, end)
                for i, level in enumerate(levels)
            ),
            key=lambda p: p.current_step,
        )
    )

    result = analyze_fi(run)

    assert to_jsonable(result) == to_jsonable(reference)
    assert analyze_fi(run, ap_results=analyze_run_aps(run)) == result


@pytest.mark.parametrize("neuron_preset", _REGULAR_PRESETS)
def test_run_fi_brackets_the_rheobase(
    neuron_preset: str, fi_runs: dict[str, ClampRun]
) -> None:
    """A quiescent preset's rheobase is bracketed by the protocol step below it.

    Args:
        neuron_preset: The neuron preset under test.
        fi_runs: The simulated F-I runs.
    """
    run = fi_runs[neuron_preset]
    estimate = estimate_rheobase(analyze_fi(run))

    levels = [level for level in run.protocol.step_levels if level is not None]
    assert estimate.fires_spontaneously is False
    assert estimate.rheobase is not None
    assert estimate.rheobase == estimate.lowest_firing_step
    assert estimate.rheobase > 0.0
    below = levels[levels.index(estimate.rheobase) - 1]
    assert estimate.highest_silent_step == pytest.approx(below)


def test_purkinje_has_no_rheobase_because_it_fires_spontaneously(
    fi_runs: dict[str, ClampRun],
) -> None:
    """The Purkinje neuron fires with no injected current, so has no rheobase.

    Args:
        fi_runs: The simulated F-I runs.
    """
    fi = analyze_fi(fi_runs[PURKINJE])
    estimate = estimate_rheobase(fi)

    assert estimate.fires_spontaneously is True
    assert estimate.rheobase is None
    assert all(p.pre_stimulus_spike_count >= 1 for p in fi.points)


@pytest.mark.parametrize("neuron_preset", _REGULAR_PRESETS)
def test_run_hyperpolarization_matches_the_rebuilt_window_and_levels(
    neuron_preset: str, hyperpolarization_runs: dict[str, ClampRun]
) -> None:
    """The run-level sag analysis equals measuring each sweep with rebuilt timing.

    Args:
        neuron_preset: The neuron preset under test.
        hyperpolarization_runs: The simulated hyperpolarization runs.
    """
    run = hyperpolarization_runs[neuron_preset]
    start, end, levels = _rebuilt_window_and_levels(
        neuron_preset, HYPERPOLARIZATION_STEPS
    )
    time, voltage = run.results["time"], run.results["voltage"]
    reference = HyperpolarizationAnalysisResult(
        points=sorted(
            (
                compute_sag_point(
                    time[i],
                    voltage[i],
                    analyze_aps(time[i], voltage[i]),
                    level,
                    start,
                    end,
                )
                for i, level in enumerate(levels)
            ),
            key=lambda p: p.current_step,
        )
    )

    result = analyze_hyperpolarization(run)

    assert to_jsonable(result) == to_jsonable(reference)
    assert result.fires_spontaneously is False
    assert analyze_hyperpolarization(run, ap_results=analyze_run_aps(run)) == result


def test_unheld_trn_hyperpolarization_reports_spontaneous_firing() -> None:
    """Without a hold, TRN rebound counts are flagged as including its own firing."""
    run = _simulate_preset_run(TRN, HYPERPOLARIZATION_STEPS, holding_current=0.0)
    result = analyze_hyperpolarization(run)
    assert result.fires_spontaneously is True


def test_fi_slope_leaves_out_depolarization_block() -> None:
    """The cortical fit ends below the step that blocks after two spikes.

    The block starts above the preset's own range, so the steps go further.
    """
    fi = analyze_fi(
        _simulate_preset_run(CORTICAL_PYRAMIDAL, FI_CURVE, max_stimulus=16.5)
    )
    blocked = fi.points[-1]
    assert not blocked.fires_throughout
    assert blocked.mean_firing_rate == max(r for r in fi.mean_firing_rates if r)

    slope = estimate_fi_slope(fi)

    assert slope is not None
    assert slope.slope > 0.0
    assert slope.highest_step < blocked.current_step


def test_fi_slope_leaves_out_onset_bursts() -> None:
    """The thalamic relay fit starts above the steps that only burst at onset."""
    fi = analyze_fi(_simulate_preset_run(THALAMIC_RELAY, FI_CURVE))
    bursts = [p for p in fi.points if p.spike_count and not p.fires_throughout]
    assert bursts

    slope = estimate_fi_slope(fi)

    assert slope is not None
    assert slope.slope > 0.0
    assert slope.lowest_step > max(p.current_step for p in bursts)


def test_fi_slope_of_a_spontaneously_firing_neuron() -> None:
    """The Purkinje neuron has a slope although it has no rheobase."""
    run = _simulate_preset_run(PURKINJE, FI_CURVE)
    fi = analyze_fi(run)
    assert estimate_rheobase(fi).rheobase is None

    slope = estimate_fi_slope(fi, area_cm2=run.neuron.area_cm2)

    assert slope is not None
    assert slope.slope > 0.0
    assert slope.lowest_step == 0.0
    assert slope.slope_hz_per_na is not None
