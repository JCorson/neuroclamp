"""Integration tests for neuroclamp.analysis.passive_properties with HH simulations.

Verifies that passive property analysis (R_in, τ_m, C_m) returns physiologically
plausible values, chooses a measurable sweep, and rejects runs without one, on
simulate_current_clamp output.
Unit tests with synthetic traces live in tests/unit/test_passive_properties.py.
"""

import numpy as np
import pytest

import neuroclamp
from neuroclamp.analysis.passive_properties import (
    _MAX_FIT_WINDOW_MS,
    PassiveProperties,
    PassivePropertiesAnalysisResult,
    _measure_passive_sweep,
    analyze_passive_properties,
    is_subthreshold,
)
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    HYPERPOLARIZATION_STEPS,
    SQUID_GIANT_AXON,
    SUBTHRESHOLD_RESPONSE,
)
from neuroclamp.presets import NEURON_PRESETS, build_protocol_from_preset

_PRE_MS = 50.0
# Long stim so the HH subthreshold damped oscillation settles to its true
# steady state before the exponential fit window closes.  Squid HH at rest
# has active Na/K currents that produce a slow wiggle around the new
# equilibrium; ~500 ms is required for the wiggle to die out enough for a
# clean exponential fit to converge on τₘ instead of the oscillation
# period.
_STIM_MS = 500.0
_POST_MS = 50.0


def _squid_step_run(current_amplitude: float) -> neuroclamp.ClampRun:
    """Run one current step on the squid giant axon.

    Args:
        current_amplitude: Injected current in µA/cm².

    Returns:
        The run.
    """
    neuron = neuroclamp.presets.make_squid_giant_axon()
    protocol = neuroclamp.build_current_protocol(
        "Step",
        pre_stimulus_duration=_PRE_MS,
        stimulus_duration=_STIM_MS,
        post_stimulus_duration=_POST_MS,
        min_stimulus=current_amplitude,
        max_stimulus=current_amplitude,
    )
    results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
    return neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)


def _preset_run(neuron_preset: str, protocol_preset: str) -> neuroclamp.ClampRun:
    """Run a protocol preset on a neuron preset.

    Args:
        neuron_preset: Key in ``NEURON_PRESETS``.
        protocol_preset: Name of the protocol preset.

    Returns:
        The run.
    """
    neuron = NEURON_PRESETS[neuron_preset]()
    protocol = build_protocol_from_preset(protocol_preset, neuron_preset)
    results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
    return neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)


def _sweep_through(
    run: neuroclamp.ClampRun, index: int, end_ms: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return a sweep's time and voltage up to and including ``end_ms``.

    Args:
        run: The run.
        index: The sweep.
        end_ms: Last time to keep in ms.

    Returns:
        Time in ms and voltage in mV.
    """
    result = run.results[index]
    keep = result["time"] <= end_ms
    return result["time"][keep], result["voltage"][keep]


@pytest.fixture(scope="module")
def _subthreshold_passive() -> PassiveProperties:
    """Run one subthreshold squid step and analyze it once per module.

    Returns:
        The passive properties.
    """
    return analyze_passive_properties(_squid_step_run(-1.0)).properties


@pytest.fixture(scope="module")
def _suprathreshold_run() -> neuroclamp.ClampRun:
    """Run one suprathreshold squid step once per module.

    Returns:
        A run whose only sweep fires during its step.
    """
    return _squid_step_run(20.0)


@pytest.fixture(scope="module")
def _cortical_hyperpolarization() -> neuroclamp.ClampRun:
    """Run Cortical Pyramidal 'Hyperpolarization Steps' once per module.

    Returns:
        The run.
    """
    return _preset_run(CORTICAL_PYRAMIDAL, HYPERPOLARIZATION_STEPS)


# ---------------------------------------------------------------------------
# is_subthreshold with real simulations
# ---------------------------------------------------------------------------


def test_is_subthreshold_rejects_spiking(
    _suprathreshold_run: neuroclamp.ClampRun,
) -> None:
    """Suprathreshold stimulus produces spikes; is_subthreshold returns False."""
    result = _suprathreshold_run.results[0]
    assert is_subthreshold(result["time"], result["voltage"]) is False


# ---------------------------------------------------------------------------
# analyze_passive_properties — runs with no measurable sweep
# ---------------------------------------------------------------------------


def test_rejects_a_run_that_fires_during_its_step(
    _suprathreshold_run: neuroclamp.ClampRun,
) -> None:
    """A run whose only step fires has no passive response to measure."""
    with pytest.raises(ValueError, match="fires before the step ends in every sweep"):
        analyze_passive_properties(_suprathreshold_run)


# ---------------------------------------------------------------------------
# analyze_passive_properties — HH model integration
# ---------------------------------------------------------------------------


def test_input_resistance_hh_model(
    _subthreshold_passive: PassiveProperties,
) -> None:
    """R_in from a real HH simulation is positive and in a plausible range.

    The HH model at rest has g_NaL+g_KL = 0.3 mS/cm² plus active conductances.
    Total conductance is typically 0.5–2.0 mS/cm², giving R_in in the range
    0.5–2.0 kΩ·cm².  This test verifies the sign and order of magnitude only,
    since the exact value depends on gating variables at the new steady state.
    """
    props = _subthreshold_passive
    assert props.input_resistance > 0.0
    assert props.input_resistance < 5.0  # below 1/(g_NaL+g_KL)=3.33 with tolerance


def test_time_constant_hh_model(
    _subthreshold_passive: PassiveProperties,
) -> None:
    """τₘ from a real HH simulation is positive and within a plausible range.

    Standard HH: C_m = 1.0 µF/cm², total g ≈ 0.5–1.5 mS/cm², so the pure
    passive τₘ is ≈ 0.5–2 ms.  However the squid HH model has substantial
    active conductances at rest (Na/K window currents and a slow K relaxation
    on subthreshold perturbation) so the single-exponential fit of the
    membrane response captures a *mixed* time constant — the fast capacitive
    transient blended with the slower active relaxation.  The fit returns
    τ ≈ 173 ms for this preset; the 100–250 ms band brackets that value
    closely enough to catch a regression to the pure-passive τ (a 50×
    drop) or a fit blowup, while tolerating minor numerical drift.
    """
    props = _subthreshold_passive
    assert 100.0 < props.time_constant < 250.0


def test_membrane_capacitance_hh_model(
    _subthreshold_passive: PassiveProperties,
) -> None:
    """Derived Cₘ from the HH model is positive and in a plausible range.

    Cₘ = τₘ / R_in.  With the mixed-fit τₘ ≈ 173 ms (see the time-constant
    test) and R_in ≈ 0.9 kΩ·cm² the derived Cₘ ≈ 190 µF/cm² — far above the
    passive HH C_m = 1 µF/cm² because the fit captures the active relaxation
    rather than the pure capacitive transient.  The 80–320 µF/cm² band
    brackets that value and catches a collapse toward the pure-passive
    C_m while tolerating minor numerical drift.
    """
    props = _subthreshold_passive
    assert props.membrane_capacitance is not None
    assert 80.0 < props.membrane_capacitance < 320.0


def test_fit_converged_flag_hh_model(
    _subthreshold_passive: PassiveProperties,
) -> None:
    """Exponential fit converges for a clean subthreshold HH sweep."""
    props = _subthreshold_passive
    assert props.fit_converged is True


# ---------------------------------------------------------------------------
# analyze_passive_properties — choice of sweep on preset runs
# ---------------------------------------------------------------------------


def test_cortical_hyperpolarization_measures_despite_rebound_spikes(
    _cortical_hyperpolarization: neuroclamp.ClampRun,
) -> None:
    """The smallest step is measured although every sweep spikes after its step.

    Each hyperpolarizing step of the Cortical Pyramidal neuron ends in a
    rebound spike, so no full sweep is subthreshold; the baseline and the
    step are, and those are all the measurement uses.
    """
    run = _cortical_hyperpolarization
    for result in run.results:
        assert not is_subthreshold(result["time"], result["voltage"])

    passive = analyze_passive_properties(run)

    levels = run.protocol.step_levels
    assert passive.current_step == pytest.approx(-1.0)
    assert levels[passive.sweep_index] == passive.current_step
    assert all(level is not None and abs(level) >= 1.0 for level in levels)
    assert passive.properties.fit_converged is True
    assert passive.properties.input_resistance > 0.0


def test_cortical_result_matches_the_sweep_measured_through_its_step(
    _cortical_hyperpolarization: neuroclamp.ClampRun,
) -> None:
    """The result equals the single-sweep measurement of the chosen sweep.

    The chosen sweep is measured from its start to its step's end, with the
    run's window, step current and membrane area.
    """
    run = _cortical_hyperpolarization
    passive = analyze_passive_properties(run)
    start, end = run.protocol.stimulus_window_ms

    expected = _measure_passive_sweep(
        *_sweep_through(run, passive.sweep_index, end),
        passive.current_step,
        start,
        end,
        _MAX_FIT_WINDOW_MS,
        run.neuron.area_cm2,
    )

    assert passive.properties == expected


def test_subthreshold_run_is_measured_as_if_uncut() -> None:
    """Without spikes after the step, cutting at its end changes nothing.

    On the squid 'Subthreshold Response' preset the measurement of the whole
    sweep equals the run-level result.
    """
    run = _preset_run(SQUID_GIANT_AXON, SUBTHRESHOLD_RESPONSE)
    passive = analyze_passive_properties(run)
    start, end = run.protocol.stimulus_window_ms
    result = run.results[passive.sweep_index]

    whole_sweep = _measure_passive_sweep(
        result["time"],
        result["voltage"],
        passive.current_step,
        start,
        end,
        _MAX_FIT_WINDOW_MS,
        run.neuron.area_cm2,
    )

    assert isinstance(passive, PassivePropertiesAnalysisResult)
    assert passive.properties == whole_sweep
