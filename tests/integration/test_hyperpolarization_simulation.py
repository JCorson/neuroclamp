"""Integration tests for the Hyperpolarization Steps protocol across all neuron types.

Runs the preset hyperpolarization protocol (with per-neuron adjustments) through
the full simulation pipeline and verifies:
  - Structural plausibility for every preset (no NaN, in-range voltages).
  - Ih-driven sag (steady-state depolarization above the peak) for neurons
    known to express HCN channels.
  - Post-step rebound spikes for every model that produces them, covering all
    three biophysical mechanisms present in this simulator:

    * ICaT de-inactivation (thalamic relay, STN, TRN, Purkinje)
    * Ih-driven post-step overshoot (dopaminergic, cortical pyramidal)
    * HH anode-break excitation (squid giant axon)

  - Sag ratios: lower without Ih, zero in a neuron with no sagging current, and
    measurable in pacemakers held silent.

Unit tests with synthetic voltage traces live in
tests/unit/test_hyperpolarization_analysis.py.
"""

import dataclasses

import numpy as np
import pytest

import neuroclamp
from neuroclamp.analysis.hyperpolarization import (
    HyperpolarizationAnalysisResult,
    analyze_hyperpolarization,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    HYPERPOLARIZATION_STEPS,
    PURKINJE,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.presets import NEURON_PRESET_NAMES, NEURON_PRESETS


def _run_hyperpolarization_sweeps(
    preset_name: str,
    blocked_channel: str | None = None,
    **overrides: float,
) -> HyperpolarizationAnalysisResult:
    """Run the Hyperpolarization Steps preset for a neuron and return the analysis.

    Args:
        preset_name: Key in NEURON_PRESETS selecting the neuron configuration.
        blocked_channel: Name of a channel whose conductance is set to zero,
            or ``None`` to block none.
        **overrides: Protocol parameters that replace the preset's own.

    Returns:
        A :class:`HyperpolarizationAnalysisResult` from the final multi-sweep run.
    """
    neuron = NEURON_PRESETS[preset_name]()
    if blocked_channel is not None:
        assert blocked_channel in [c.name for c in neuron.channels]
        channels = tuple(
            dataclasses.replace(c, g_max=0.0) if c.name == blocked_channel else c
            for c in neuron.channels
        )
        neuron = dataclasses.replace(neuron, channels=channels)
    protocol = neuroclamp.build_protocol_from_preset(
        HYPERPOLARIZATION_STEPS, preset_name, **overrides
    )
    assert isinstance(protocol, neuroclamp.CurrentStepProtocol)
    results = neuroclamp.simulate_current_clamp(
        neuron,
        protocol.stimulus,
        initial_state=neuroclamp.starting_state(neuron, protocol.holding_current),
    )
    run = neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)
    return analyze_hyperpolarization(run)


@pytest.fixture(scope="module")
def _hyp_sweeps_by_preset() -> dict[str, HyperpolarizationAnalysisResult]:
    """Run hyperpolarization sweeps for all presets once and cache per module.

    Returns:
        Mapping from preset name to its :class:`HyperpolarizationAnalysisResult`.
    """
    return {name: _run_hyperpolarization_sweeps(name) for name in NEURON_PRESET_NAMES}


# ---------------------------------------------------------------------------
# Structural plausibility — all 9 neuron types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", NEURON_PRESET_NAMES)
def test_hyperpolarization_preset_is_structurally_plausible(
    preset_name: str,
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Hyperpolarization Steps preset runs without errors for every neuron type.

    For every neuron, the protocol must:
    - Complete without raising exceptions.
    - Return one SagPoint per current step.
    - Produce finite voltage values throughout.
    - Hyperpolarize the cell by at least 3 mV at the most negative step.
    - Show non-negative sag amplitude (steady-state ≥ peak voltage during step).

    Args:
        preset_name: Key in NEURON_PRESETS selecting the neuron configuration.
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[preset_name]

    assert len(result.points) > 0, (
        f"{preset_name}: expected at least one SagPoint, got 0"
    )

    v_rest = NEURON_PRESETS[preset_name]().v_rest

    for pt in result.points:
        assert np.isfinite(pt.peak_voltage), (
            f"{preset_name}: non-finite peak_voltage at I={pt.current_step}"
        )
        assert np.isfinite(pt.steady_state_voltage), (
            f"{preset_name}: non-finite steady_state_voltage at I={pt.current_step}"
        )
        assert pt.sag_amplitude >= 0.0, (
            f"{preset_name}: negative sag amplitude {pt.sag_amplitude:.2f} mV "
            f"at I={pt.current_step} (steady_state={pt.steady_state_voltage:.1f}, "
            f"peak={pt.peak_voltage:.1f})"
        )
        assert -150.0 <= pt.peak_voltage <= 60.0, (
            f"{preset_name}: peak voltage {pt.peak_voltage:.1f} mV out of range "
            f"[-150, 60] at I={pt.current_step}"
        )

    most_negative = result.points[0]
    assert most_negative.peak_voltage < v_rest - 3.0, (
        f"{preset_name}: most negative step (I={most_negative.current_step}) "
        f"did not hyperpolarize by ≥3 mV below v_rest ({v_rest} mV); "
        f"peak={most_negative.peak_voltage:.1f} mV"
    )


# ---------------------------------------------------------------------------
# Voltage sag (Ih) — neurons with HCN channels
# ---------------------------------------------------------------------------


def test_sag_in_cortical_pyramidal(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Cortical pyramidal shows clear Ih-driven voltage sag during hyperpolarization.

    Ih is a depolarizing inward current activated by hyperpolarization.  During
    a sustained negative step, Ih activates and drives the membrane back toward
    rest — the characteristic sag.  The most negative step should show ≥5 mV
    of sag in this model (Ih conductance is significant in the CP preset).

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[CORTICAL_PYRAMIDAL]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude > 5.0, (
        f"Cortical Pyramidal: expected sag > 5 mV at most negative step, "
        f"got {most_negative.sag_amplitude:.2f} mV "
        f"(peak={most_negative.peak_voltage:.1f},"
        f" ss={most_negative.steady_state_voltage:.1f})"
    )


def test_sag_in_thalamic_relay(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Thalamic relay neuron shows Ih-driven voltage sag during hyperpolarization.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[THALAMIC_RELAY]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude > 1.0, (
        f"Thalamic Relay: expected sag > 1 mV, got {most_negative.sag_amplitude:.2f} mV"
    )


def test_sag_in_ca1_pyramidal(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Hippocampal CA1 pyramidal neuron shows Ih-driven sag.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[CA1_PYRAMIDAL]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude > 1.0, (
        f"CA1 Pyramidal: expected sag > 1 mV, got {most_negative.sag_amplitude:.2f} mV"
    )


def test_sag_in_stn(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Subthalamic nucleus neuron shows Ih-driven sag during hyperpolarization.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[STN]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude > 2.0, (
        f"STN: expected sag > 2 mV, got {most_negative.sag_amplitude:.2f} mV"
    )


def test_sag_in_dopaminergic(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Dopaminergic neuron shows Ih-driven sag during hyperpolarization.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[DOPAMINERGIC]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude > 1.0, (
        f"Dopaminergic: expected sag > 1 mV, got {most_negative.sag_amplitude:.2f} mV"
    )


def test_squid_giant_axon_minimal_sag(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Classic HH squid axon has no Ih channel and shows minimal voltage sag.

    The HH52 model contains only Na⁺ and K⁺ conductance-based channels plus a
    passive leak.  Any apparent sag during hyperpolarization comes from K channel
    deactivation (reduction in outward current), which is a small effect in mV:
    below 2 mV across the full current range of the preset.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[SQUID_GIANT_AXON]
    for pt in result.points:
        assert pt.sag_amplitude < 2.0, (
            f"Squid: unexpected sag {pt.sag_amplitude:.2f} mV at I={pt.current_step} "
            f"(no Ih in classic HH)"
        )


# ---------------------------------------------------------------------------
# Sag ratio
# ---------------------------------------------------------------------------


def test_blocking_ih_lowers_the_ca1_sag_ratio(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Blocking Ih lowers the CA1 sag ratio at every step.

    At -3 µA/cm² the ratio falls from about 0.19 to near zero. At weaker steps
    some sag remains without Ih, from K⁺ current that closes on
    hyperpolarization.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    control = _hyp_sweeps_by_preset[CA1_PYRAMIDAL]
    blocked = _run_hyperpolarization_sweeps(CA1_PYRAMIDAL, blocked_channel="h")
    for with_ih, without_ih in zip(control.sag_ratios, blocked.sag_ratios, strict=True):
        assert with_ih is not None and without_ih is not None
        assert without_ih < with_ih
    assert control.current_steps[0] == pytest.approx(-3.0)
    assert control.sag_ratios[0] == pytest.approx(0.19, abs=0.02)
    assert blocked.sag_ratios[0] == pytest.approx(0.0, abs=0.01)


def test_sag_ratio_is_zero_in_fast_spiking_interneuron(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """The interneuron, with no Ih, settles without sag at every step.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    ratios = _hyp_sweeps_by_preset[FAST_SPIKING_INTERNEURON].sag_ratios
    assert ratios == pytest.approx([0.0] * len(ratios), abs=1e-3)


def test_squid_axon_sags_without_ih(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """K⁺ channels closing on hyperpolarization give the squid axon a sag ratio.

    The effect shrinks as the step nears E_K (about -77 mV), since closing K⁺
    channels below it removes no outward current, and is gone at the strongest
    step.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    ratios = [
        r for r in _hyp_sweeps_by_preset[SQUID_GIANT_AXON].sag_ratios if r is not None
    ]
    assert len(ratios) == len(_hyp_sweeps_by_preset[SQUID_GIANT_AXON].points)
    assert ratios[0] == pytest.approx(0.0, abs=1e-3)
    assert ratios[-3] < ratios[-2] < ratios[-1]
    assert ratios[-1] > 0.2


def test_rebound_spikes_leave_the_sag_ratio_measurable(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Spikes evoked by the end of the step do not remove the ratio.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    most_negative = _hyp_sweeps_by_preset[CORTICAL_PYRAMIDAL].points[0]
    assert most_negative.rebound_spike_count >= 1
    assert most_negative.sag_ratio is not None
    assert most_negative.sag_ratio > 0.2


def test_cortical_pyramidal_sag_is_moderate_on_every_step(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Less than 40% of the pyramidal cell's hyperpolarization relaxes back.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    points = _hyp_sweeps_by_preset[CORTICAL_PYRAMIDAL].points
    assert len(points) == 5
    for point in points:
        assert point.sag_ratio is not None
        assert 0.1 < point.sag_ratio < 0.4


def test_held_trn_has_a_sag_ratio_and_rebound_burst(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """The reticular neuron's hold silences it and leaves its rebound burst.

    The burst after the two weakest steps starts too late for most of its
    spikes to fall within the rebound window, so only the three strongest are
    checked for one.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[TRN]
    assert not result.fires_spontaneously
    for point in result.points:
        assert point.sag_ratio is not None
        assert 0.2 < point.sag_ratio < 0.3
    for point in result.points[:3]:
        assert point.rebound_spike_count >= 5


@pytest.mark.parametrize("lead_in_ms", [50.0, 1000.0])
def test_trn_sag_ratio_does_not_depend_on_the_lead_in(
    lead_in_ms: float,
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """The held reticular neuron has the same sag ratios after any lead-in.

    Args:
        lead_in_ms: Time before the step, in ms.
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    expected = _hyp_sweeps_by_preset[TRN].sag_ratios
    result = _run_hyperpolarization_sweeps(TRN, pre_stimulus_duration=lead_in_ms)
    assert None not in expected
    assert result.sag_ratios == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ("preset_name", "lowest", "highest"), [(PURKINJE, 0.7, 0.85), (STN, 0.5, 0.8)]
)
def test_held_pacemakers_have_a_sag_ratio_and_rebound(
    preset_name: str,
    lowest: float,
    highest: float,
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """The preset's holding current silences the cell and leaves its rebound.

    Args:
        preset_name: Key in NEURON_PRESETS selecting the neuron configuration.
        lowest: Lower bound of the sag ratio at every step.
        highest: Upper bound of the sag ratio at every step.
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[preset_name]
    assert not result.fires_spontaneously
    for point in result.points:
        assert point.sag_ratio is not None
        assert lowest < point.sag_ratio < highest
        assert point.rebound_spike_count >= 1


# ---------------------------------------------------------------------------
# Post-inhibitory rebound burst — neurons with T-type Ca²⁺
# ---------------------------------------------------------------------------


def test_rebound_burst_in_thalamic_relay(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Thalamic relay neuron fires a rebound burst after hyperpolarization release.

    Sustained hyperpolarization de-inactivates T-type Ca²⁺ channels (ICaT).
    When the step ends, the return to resting potential activates ICaT and drives
    a burst of action potentials — the post-inhibitory rebound.  At the most
    negative current step (−10 µA/cm² base preset), ≥1 rebound spike is expected
    within 50 ms of step offset.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[THALAMIC_RELAY]
    most_negative = result.points[0]
    assert most_negative.rebound_spike_count >= 1, (
        f"Thalamic Relay: expected ≥1 rebound spike after most negative step, "
        f"got {most_negative.rebound_spike_count} "
        f"(peak={most_negative.peak_voltage:.1f} mV)"
    )


def test_hyperpolarization_sag_in_ca1_pyramidal(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """CA1 pyramidal neuron shows Ih-driven sag during hyperpolarization.

    The Pospischil Na⁺/K⁺ kinetics (34 °C reference) produce sufficient outward
    K⁺ current on step release that the threshold for post-inhibitory rebound
    is not reached in this stimulus range.  Ih-driven sag is still the
    distinguishing feature verified here.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[CA1_PYRAMIDAL]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude > 0.0, (
        f"CA1 Pyramidal: expected Ih-driven sag at most negative step, "
        f"got sag_amplitude={most_negative.sag_amplitude:.2f} mV"
    )


# ---------------------------------------------------------------------------
# HH anode-break, Ih overshoot, and Kv3.1 rebound — non-ICaT neurons
# ---------------------------------------------------------------------------


def test_anode_break_in_squid_giant_axon(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Squid giant axon fires a post-hyperpolarization spike via HH anode-break.

    The plain HH52 model contains only Na⁺, K⁺, and leak conductances — no
    T-type Ca²⁺ or Ih channels.  Nevertheless, deep hyperpolarization (~−98 mV)
    fully de-inactivates the Na⁺ h-gate (h_inf ≈ 0.996, τ_h ≈ 2.5 ms) and
    deactivates the K⁺ n-gate (n_inf ≈ 0.002) within the 300 ms step.  When the
    step ends, the m-gate activates rapidly as the membrane recovers while h is
    still elevated and g_K is negligible, triggering a post-hyperpolarization
    action potential — classic anode-break excitation first described by Hodgkin
    & Huxley (1952, J. Physiol. 117:500).

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[SQUID_GIANT_AXON]
    most_negative = result.points[0]
    assert most_negative.rebound_spike_count >= 1, (
        f"Squid Giant Axon: expected ≥1 anode-break spike after most negative step, "
        f"got {most_negative.rebound_spike_count} "
        f"(peak={most_negative.peak_voltage:.1f} mV)"
    )


def test_rebound_in_cortical_pyramidal(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Cortical pyramidal neuron fires a rebound spike driven by Ih and INaP.

    The cortical pyramidal preset reaches ~−116 mV at the most negative step
    (−5 µA/cm²).  Ih that activated during the step still conducts after release
    and carries the membrane past rest, where INaP brings it to threshold.  The
    cell has no ICaT.  Weaker steps also evoke a rebound spike, but it comes
    after the 50 ms window in which rebound spikes are counted.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[CORTICAL_PYRAMIDAL]
    most_negative = result.points[0]
    assert most_negative.rebound_spike_count >= 1, (
        f"Cortical Pyramidal: expected ≥1 rebound spike after most negative step, "
        f"got {most_negative.rebound_spike_count} "
        f"(peak={most_negative.peak_voltage:.1f} mV)"
    )


def test_hyperpolarization_in_fast_spiking_interneuron(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Fast-spiking interneuron hyperpolarizes cleanly with no Ih sag.

    The FSI has no HCN channels, so hyperpolarizing steps produce a flat
    voltage deflection with zero sag amplitude.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[FAST_SPIKING_INTERNEURON]
    most_negative = result.points[0]
    assert most_negative.sag_amplitude < 0.01, (
        f"Fast-Spiking Interneuron: expected zero sag (no Ih), "
        f"got sag_amplitude={most_negative.sag_amplitude:.4f} mV"
    )


def test_rebound_in_dopaminergic(
    _hyp_sweeps_by_preset: dict[str, HyperpolarizationAnalysisResult],
) -> None:
    """Dopaminergic neuron fires rebound spikes after hyperpolarization.

    Steps of −4 to −2 µA/cm² take the cell to about −94 to −108 mV, where Ih
    (g_Ih = 0.20 mS/cm²) activates and the T-type Ca²⁺ current recovers from
    inactivation.  On release both drive the membrane above threshold, and
    the cell fires two rebound spikes before resuming its pacemaker
    ramp.

    Args:
        _hyp_sweeps_by_preset: Module-scoped cache of all preset sweep results.
    """
    result = _hyp_sweeps_by_preset[DOPAMINERGIC]
    most_negative = result.points[0]
    assert most_negative.rebound_spike_count >= 1, (
        f"Dopaminergic: expected ≥1 Ih-driven rebound spike after most negative "
        f"step, got {most_negative.rebound_spike_count} "
        f"(peak={most_negative.peak_voltage:.1f} mV)"
    )
