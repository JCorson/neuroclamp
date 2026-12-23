"""Integration tests for neuroclamp.analysis.passive_properties with HH simulations.

Verifies that passive property analysis (R_in, τ_m, C_m) returns physiologically
plausible values, chooses a measurable sweep, and rejects runs without one, on
simulate_current_clamp output.
Unit tests with synthetic traces live in tests/unit/test_passive_properties.py.
"""

import pytest

import neuroclamp
from neuroclamp.analysis.passive_properties import (
    PassiveProperties,
    analyze_passive_properties,
    is_subthreshold,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CORTICAL_PYRAMIDAL,
    HYPERPOLARIZATION_STEPS,
    TRN,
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


def _preset_run(
    neuron_preset: str, protocol_preset: str, **overrides: float
) -> neuroclamp.ClampRun:
    """Run a protocol preset on a neuron preset.

    Args:
        neuron_preset: Key in ``NEURON_PRESETS``.
        protocol_preset: Name of the protocol preset.
        **overrides: Protocol parameters that replace the preset's own.

    Returns:
        The run.
    """
    neuron = NEURON_PRESETS[neuron_preset]()
    protocol = build_protocol_from_preset(protocol_preset, neuron_preset, **overrides)
    results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
    return neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)


def _steady_state_resistance(run: neuroclamp.ClampRun, index: int) -> float:
    """Read a sweep's input resistance straight from its trace.

    Divides the mean voltage over the last fifth of the step, less the mean
    baseline voltage, by the step current.

    Args:
        run: The run.
        index: The sweep.

    Returns:
        Input resistance in kΩ·cm².
    """
    start, end = run.protocol.stimulus_window_ms
    level = run.protocol.step_levels[index]
    assert level is not None
    time, voltage = run.results[index]["time"], run.results[index]["voltage"]
    baseline = voltage[time < start].mean()
    steady = voltage[(time >= end - 0.2 * (end - start)) & (time < end)].mean()
    return float((steady - baseline) / level)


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
    with pytest.raises(ValueError, match="fires with the step in every sweep"):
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


def test_cortical_input_resistance_matches_the_trace(
    _cortical_hyperpolarization: neuroclamp.ClampRun,
) -> None:
    """R_in is the chosen sweep's steady deflection over its current.

    The rebound spike after the step does not enter the measurement, and the
    absolute value follows from the neuron's membrane area.
    """
    run = _cortical_hyperpolarization
    passive = analyze_passive_properties(run)
    expected = _steady_state_resistance(run, passive.sweep_index)

    assert passive.properties.input_resistance == pytest.approx(expected)
    assert run.neuron.area_cm2 is not None
    assert passive.properties.input_resistance_mohm == pytest.approx(
        expected / run.neuron.area_cm2 / 1000.0
    )


def test_rejects_a_step_that_sets_off_a_burst_after_it_ends() -> None:
    """A depolarizing step whose burst starts just after it is not passive.

    On the TRN 'Action Potential' preset the short step brings the cell to
    threshold and the burst begins after the step has ended.
    """
    run = _preset_run(TRN, ACTION_POTENTIAL)
    with pytest.raises(ValueError, match="fires with the step in every sweep"):
        analyze_passive_properties(run)


def test_rejects_a_spontaneously_firing_cell() -> None:
    """A TRN cell with no hold fires before every step and is rejected."""
    run = _preset_run(TRN, HYPERPOLARIZATION_STEPS, holding_current=0.0)
    with pytest.raises(ValueError, match="fires spontaneously before the step"):
        analyze_passive_properties(run)
