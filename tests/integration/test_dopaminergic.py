"""Behavioral tests for the SNc Dopaminergic neuron preset.

Pins the SNc DA pacemaker phenotype: autonomous firing within the published
in-vitro range (Grace & Bunney 1984; Liss & Roeper 2008) sustained by the
Cav1.3 + INaP_SNc subthreshold ramp and an SK-shaped medium AHP (Putzier 2009
+ Drion 2011 reconciliation), somatic Ca²⁺ handling matched to Foehring et
al. (2009), pacing that survives Cav1.3 block (Guzman et al. 2009), and
depolarization block under strong sustained drive (Tucker et al. 2012).
"""

from dataclasses import replace

import numpy as np
import pytest

from neuroclamp.analysis.ap_metrics import analyze_aps_from_result
from neuroclamp.clamp_simulations import (
    simulate_current_clamp,
    simulate_voltage_clamp,
)
from neuroclamp.constants import SIM_SAMPLING_FREQ
from neuroclamp.neuron import Neuron
from neuroclamp.presets import make_dopaminergic
from neuroclamp.protocols import step_current, step_voltage
from tests.integration._ap_shape import assert_ap_shape

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# 5 s zero-current trace gives ~25 spikes at the preset's pacing rate, enough
# for stable AP-shape statistics.
_DA_SPONT_DURATION_MS = 5000.0
# Modest depolarizing step verifying sustained driven firing below the
# depolarization-block range.
_DA_STEP_DURATION_MS = 2000.0
_DA_STEP_CURRENT = 1.0
_DA_REFERENCE = "Grace & Bunney 1984 / Putzier 2009 / Drion 2011 / Tucker 2012"


@pytest.fixture
def da_neuron() -> Neuron:
    """Dopaminergic SNc neuron instance for all tests in this module."""
    return make_dopaminergic()


@pytest.fixture
def da_spont_result(da_neuron: Neuron):
    """5 s of autonomous (zero-current) pacing."""
    duration_samples = int(_DA_SPONT_DURATION_MS * SIM_SAMPLING_FREQ / 1000.0)
    zero_current = np.zeros(duration_samples + 1)
    return simulate_current_clamp(da_neuron, current_external=zero_current)


@pytest.fixture
def da_ap_shape_result(da_spont_result):
    """AP analysis under the autonomous (zero-current) pacing protocol."""
    return analyze_aps_from_result(da_spont_result)


def _ms_to_samples(ms: float) -> int:
    """Convert ms to simulation samples at SIM_SAMPLING_FREQ."""
    return int(ms * SIM_SAMPLING_FREQ / 1000.0)


def _upward_zero_crossings(voltage: np.ndarray) -> np.ndarray:
    """Return the sample indices where the voltage rises through 0 mV.

    Args:
        voltage: Membrane voltage trace in mV.

    Returns:
        Indices of the first sample at or above 0 mV in each crossing.
    """
    return np.flatnonzero((voltage[1:] > 0.0) & (voltage[:-1] <= 0.0)) + 1


def _assert_regular_pacing(voltage: np.ndarray) -> None:
    """Assert single-spike pacing: no doublets and a steady interspike interval.

    The first second is skipped so the starting state does not count.

    Args:
        voltage: Membrane voltage trace in mV.
    """
    onsets = _upward_zero_crossings(voltage)
    onsets = onsets[onsets > _ms_to_samples(1000.0)]
    assert onsets.size >= 4
    isi_ms = np.diff(onsets) * 1000.0 / SIM_SAMPLING_FREQ
    assert isi_ms.min() > 50.0
    assert isi_ms.std() / isi_ms.mean() < 0.2


def _without_channel(neuron: Neuron, name: str) -> Neuron:
    """Return the neuron with one channel's conductance set to zero.

    Args:
        neuron: The neuron to modify.
        name: Name of the channel to block.

    Returns:
        A copy of the neuron with that channel's ``g_max`` set to 0.
    """
    assert name in [ch.name for ch in neuron.channels]
    channels = tuple(
        replace(ch, g_max=0.0) if ch.name == name else ch for ch in neuron.channels
    )
    return replace(neuron, channels=channels)


# ---------------------------------------------------------------------------
# Spontaneous pacemaking — Grace & Bunney (1984), 1–5 Hz in vitro.
# ---------------------------------------------------------------------------


def test_da_spontaneous_pacemaking(da_ap_shape_result) -> None:
    """SNc DA neurons fire autonomously within the published in-vitro range.

    SNc DA in-vitro firing rates span 1–8 Hz across published preparations:
    Grace & Bunney 1984: 1–5 Hz; Wilson & Callaway 2000: ~3 Hz; Liss &
    Roeper 2008: 1–8 Hz; Tucker et al. 2012 controls: 4–6 Hz.  The model
    paces at about 5 Hz through the Putzier+Drion subthreshold ramp
    (Cav1.3 with V½ = −31.1 mV plus INaP_SNc with V½ = −65 mV) balanced
    against the SK-shaped medium AHP.  The (3.0, 6.5) band is a regression
    guard inside the published window.
    """
    assert_ap_shape(
        da_ap_shape_result,
        reference=_DA_REFERENCE,
        firing_rate_hz=(3.0, 6.5),
        min_spike_count=15,
    )


@pytest.mark.parametrize(
    "v_start,ca_start",
    [
        (-55.0, 1.0e-4),
        (-67.5, 1.0e-4),
        (-45.0, 1.0e-4),
        (-75.0, 1.0e-4),
        (-90.0, 1.0e-4),
        (-67.5, 5.0e-4),
    ],
)
def test_da_paces_from_any_starting_state(
    da_neuron: Neuron, v_start: float, ca_start: float
) -> None:
    """With no stimulus, the cell ends up pacing wherever it starts.

    Args:
        da_neuron: The SNc dopaminergic neuron.
        v_start: Starting membrane voltage in mV.
        ca_start: Starting intracellular Ca²⁺ concentration in mM.
    """
    assert da_neuron.calcium_dynamics is not None
    neuron = replace(
        da_neuron,
        v_rest=v_start,
        calcium_dynamics=replace(da_neuron.calcium_dynamics, ca_init=ca_start),
    )
    result = simulate_current_clamp(
        neuron, current_external=np.zeros(_ms_to_samples(4000.0))
    )
    late = np.asarray(result["voltage"][_ms_to_samples(2000.0) :])
    assert _upward_zero_crossings(late).size >= 6


def test_da_keeps_pacing_with_ih_blocked(da_neuron: Neuron) -> None:
    """Blocking Ih leaves the cell pacing regularly, at a slower rate.

    Ih sets the pacemaker rate in only a subset of SNc DA neurons and is not
    needed for pacemaking (Neuhoff et al. 2002, J. Neurosci. 22:1290).  The
    cell keeps firing single spikes at a steady interval rather than
    doublets.

    Args:
        da_neuron: The SNc dopaminergic neuron.
    """
    result = simulate_current_clamp(
        _without_channel(da_neuron, "h"),
        current_external=np.zeros(_ms_to_samples(_DA_SPONT_DURATION_MS)),
    )
    ap = analyze_aps_from_result(result)
    assert_ap_shape(
        ap, reference=_DA_REFERENCE, firing_rate_hz=(1.5, 6.5), min_spike_count=8
    )
    _assert_regular_pacing(np.asarray(result["voltage"]))


def test_da_keeps_pacing_with_cav13_blocked(da_neuron: Neuron) -> None:
    """Blocking Cav1.3 leaves the cell pacing regularly, without block.

    SNc DA neurons keep their pacemaking under L-type Ca²⁺ channel block
    (Guzman et al. 2009, J. Neurosci. 29:11011).  N- and T-type Ca²⁺ entry
    still activates SK, so each spike is still followed by an AHP and the
    mean membrane potential stays far below the block plateau.

    Args:
        da_neuron: The SNc dopaminergic neuron.
    """
    result = simulate_current_clamp(
        _without_channel(da_neuron, "Cav1.3"),
        current_external=np.zeros(_ms_to_samples(_DA_SPONT_DURATION_MS)),
    )
    ap = analyze_aps_from_result(result)
    assert_ap_shape(
        ap,
        reference="Guzman et al. 2009",
        firing_rate_hz=(2.0, 7.0),
        min_spike_count=10,
        ahp_mv=(-95.0, -65.0),
    )
    assert float(np.mean(result["voltage"])) < -60.0
    _assert_regular_pacing(np.asarray(result["voltage"]))


# ---------------------------------------------------------------------------
# Somatic Ca²⁺ handling — Foehring et al. (2009), J. Neurophysiol. 102:2326.
# ---------------------------------------------------------------------------


def test_da_spike_calcium_transient_matches_soma_recordings(da_spont_result) -> None:
    """Each spontaneous AP raises somatic Ca²⁺ by about 0.3 µM.

    Foehring et al. (2009) measured a single-AP somatic Ca²⁺ transient of
    about 0.29 µM in SNc DA neurons.  The rise is taken from 5 ms before each
    spike's upstroke to the peak in the following 30 ms; the first second is
    skipped so the starting state does not count.

    Args:
        da_spont_result: Simulation result for 5 s of autonomous pacing.
    """
    voltage = np.asarray(da_spont_result["voltage"])
    ca_um = np.asarray(da_spont_result["ca_i"]) * 1e3
    onsets = _upward_zero_crossings(voltage)
    onsets = onsets[onsets > _ms_to_samples(1000.0)]
    assert onsets.size >= 10
    rises = [
        ca_um[i : i + _ms_to_samples(30.0)].max() - ca_um[i - _ms_to_samples(5.0)]
        for i in onsets
    ]
    assert float(np.mean(rises)) == pytest.approx(0.3, abs=0.06)


def test_da_sk_mostly_closed_at_calcium_floor(da_neuron: Neuron) -> None:
    """At the 100 nM Ca²⁺ floor SK carries a small fraction of the leak.

    SK in SNc DA neurons is activated by spike-driven Ca²⁺ entry, not by the
    resting Ca²⁺ level.  At ``ca_rest`` the SK gate is under 2 % open, so
    its conductance is under a tenth of the leak conductance.

    Args:
        da_neuron: The SNc dopaminergic neuron.
    """
    assert da_neuron.calcium_dynamics is not None
    ca_rest = da_neuron.calcium_dynamics.ca_rest
    channels = {ch.name: ch for ch in da_neuron.channels}
    (gate,) = channels["SK"].gating_variables
    alpha = gate.alpha(-70.0, ca_rest)
    q_inf = alpha / (alpha + gate.beta(-70.0, ca_rest))
    assert q_inf < 0.02
    g_leak = channels["NaL"].g_max + channels["KL"].g_max
    assert channels["SK"].g_max * q_inf < 0.1 * g_leak


# ---------------------------------------------------------------------------
# Modest depolarization sustains firing; strong drive enters block.
# ---------------------------------------------------------------------------


def test_da_modest_step_sustains_firing(da_neuron: Neuron) -> None:
    """A 1 µA/cm² step keeps the cell firing without entering block.

    Real SNc DA neurons enter depolarization block above ~100 pA injected
    current at long sustained drive (Tucker et al. 2012); for a 50 pF cell
    that is roughly 2 µA/cm².  A 1 µA/cm² step sits inside the
    regular-firing range; 2 s of 1 µA/cm² should produce sustained firing
    in a band consistent with regular tonic mode (1–15 Hz).
    """
    protocol = step_current(
        duration=_DA_STEP_DURATION_MS,
        current_amplitude=_DA_STEP_CURRENT,
    )
    result = simulate_current_clamp(da_neuron, current_external=protocol)
    ap = analyze_aps_from_result(result)
    assert_ap_shape(
        ap,
        reference=_DA_REFERENCE,
        firing_rate_hz=(1.0, 15.0),
        min_spike_count=4,
    )


@pytest.mark.parametrize(
    "amplitude,in_block",
    [(1.0, False), (5.0, True)],
)
def test_da_sustained_drive_enters_depolarization_block(
    da_neuron: Neuron, amplitude: float, in_block: bool
) -> None:
    """Strong sustained drive holds the cell in depolarization block.

    SNc DA neurons enter depolarization block from about 100 pA of
    sustained drive (Tucker et al. 2012, J. Neurophysiol. 108:288).  The
    somatic model needs more, about 5 µA/cm² (250 pA) for this 50 pF cell,
    because it lacks dendritic Na⁺ inactivation (#323).  Over the last
    300 ms of a 1 s step, 1 µA/cm² leaves the cell pacing with deep AHPs
    (mean V below −65 mV), while 5 µA/cm² leaves it on a plateau above
    −60 mV with no full AP crossing 0 mV.

    Args:
        da_neuron: The SNc dopaminergic neuron.
        amplitude: Step amplitude in µA/cm².
        in_block: Whether the step is expected to push the cell into block.
    """
    result = simulate_current_clamp(
        da_neuron, step_current(duration=1000.0, current_amplitude=amplitude)
    )
    late = np.asarray(result["voltage"][-_ms_to_samples(300.0) :])
    if in_block:
        assert float(late.mean()) > -60.0
        assert _upward_zero_crossings(late).size == 0
    else:
        assert float(late.mean()) < -65.0


# ---------------------------------------------------------------------------
# UI default F-I protocol — 200 ms steps over 0–12 µA/cm² in 1.5 µA/cm² steps.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("amplitude", [0.0, 1.5, 3.0])
def test_da_ui_fi_protocol_fires_below_block(
    da_neuron: Neuron, amplitude: float
) -> None:
    """Low steps of the UI F-I sweep fire full APs without a block plateau.

    At about 5 Hz a 200 ms window holds at least one spontaneous AP, and
    depolarizing steps add more.

    Args:
        da_neuron: The SNc dopaminergic neuron.
        amplitude: Step amplitude in µA/cm².
    """
    protocol = step_current(duration=200.0, current_amplitude=amplitude)
    result = simulate_current_clamp(da_neuron, current_external=protocol)
    voltage = np.asarray(result["voltage"])
    assert _upward_zero_crossings(voltage).size >= 1
    window = _ms_to_samples(150.0)
    rolling_mean = np.convolve(voltage, np.ones(window) / window, mode="valid")
    assert np.max(rolling_mean) < -50.0


@pytest.mark.parametrize("amplitude", [9.0, 10.5, 12.0])
def test_da_ui_fi_protocol_blocks_at_high_drive(
    da_neuron: Neuron, amplitude: float
) -> None:
    """High steps of the UI F-I sweep fire one AP and then enter block.

    In a 200 ms step the strongest drives fire one AP and then hold the
    cell in depolarization block (Tucker et al. 2012), with the 150 ms
    rolling-mean voltage above −45 mV.

    Args:
        da_neuron: The SNc dopaminergic neuron.
        amplitude: Step amplitude in µA/cm².
    """
    protocol = step_current(duration=200.0, current_amplitude=amplitude)
    result = simulate_current_clamp(da_neuron, current_external=protocol)
    voltage = np.asarray(result["voltage"])
    assert 1 <= _upward_zero_crossings(voltage).size <= 2
    window = _ms_to_samples(150.0)
    rolling_mean = np.convolve(voltage, np.ones(window) / window, mode="valid")
    assert np.max(rolling_mean) > -45.0


# ---------------------------------------------------------------------------
# AP shape — DA pacemaker phenotype, Grace & Bunney (1984);
# Komendantov et al. (2004); Lacey et al. (1989).
# ---------------------------------------------------------------------------


def test_da_ap_threshold_in_da_range(da_ap_shape_result) -> None:
    """Mean AP threshold falls in the DA range (−55 to −40 mV)."""
    assert_ap_shape(
        da_ap_shape_result,
        reference=_DA_REFERENCE,
        threshold_mv=(-55.0, -40.0),
    )


def test_da_ap_half_width_in_da_range(da_ap_shape_result) -> None:
    """Mean AP half-width falls in the 1.0–3.5 ms band.

    The model's spike (about 1.1 ms) is narrower than in typical SNc DA
    recordings: with an SK conductance small enough for a recorded-like AHP,
    the Komendantov Kdr repolarizes the spike on its own.  The lower bound
    admits that spike and still catches further narrowing (#472).
    """
    assert_ap_shape(
        da_ap_shape_result,
        reference=_DA_REFERENCE,
        half_width_ms=(1.0, 3.5),
    )


def test_da_ap_peak_voltage_in_da_range(da_ap_shape_result) -> None:
    """Mean AP peak voltage falls within the DA range (+10 to +40 mV)."""
    assert_ap_shape(
        da_ap_shape_result,
        reference=_DA_REFERENCE,
        peak_mv=(10.0, 40.0),
    )


def test_da_spikes_repolarize_without_plateau(da_spont_result) -> None:
    """Each spontaneous AP repolarizes below −50 mV within 5 ms of its peak.

    Real SNc DA APs are a few ms wide and are followed by a medium AHP
    (Grace & Bunney 1984; Putzier et al. 2009).  A plateau hanging near
    −30 mV after the spike would mean Cav1.3 and Na⁺ window currents
    dominate repolarization, which the half-width metric does not catch
    (half-width is measured at the spike midpoint, which the trace can cross
    cleanly even when V parks at −30 mV afterward).  The first second is
    skipped so the starting state does not count.

    Args:
        da_spont_result: Simulation result for 5 s of autonomous pacing.
    """
    voltage = np.asarray(da_spont_result["voltage"])
    onsets = _upward_zero_crossings(voltage)
    onsets = onsets[onsets > _ms_to_samples(1000.0)]
    assert onsets.size >= 10
    for onset in onsets:
        peak = onset + int(np.argmax(voltage[onset : onset + _ms_to_samples(3.0)]))
        v_after = voltage[peak : peak + _ms_to_samples(5.0)]
        assert float(np.min(v_after)) < -50.0, (
            f"AP plateau detected: V stays above −50 mV for 5 ms after the "
            f"peak at sample {peak} (min V = {np.min(v_after):.2f} mV)."
        )


def test_da_ap_ahp_depth_in_da_range(da_ap_shape_result) -> None:
    """Mean AHP trough lies between −88 and −65 mV.

    ``analyze_aps`` measures the minimum V between a spike peak and the next
    threshold crossing, i.e. the bottom of the SK-driven medium AHP.  The
    model's trough (about −85 mV) is deeper than the −55 to −65 mV interspike
    troughs recorded in SNc DA neurons (Lacey et al. 1989); a shallower
    trough at this rate needs an SNc A-type K⁺ current (#472).  The band
    still rejects a trough drawn to E_K (≈ −95 mV) by an oversized SK and a
    depolarization-block phenotype with no AHP at all.
    """
    assert_ap_shape(
        da_ap_shape_result,
        reference=_DA_REFERENCE,
        ahp_mv=(-88.0, -65.0),
    )


# ---------------------------------------------------------------------------
# Slow Na inactivation engagement and depol-block recovery — issue #330.
# ---------------------------------------------------------------------------

# Upper bound of the UI F-I sweep (see
# test_da_ui_fi_protocol_blocks_at_high_drive), used as the sustained drive.
_DA_DEPOL_DRIVE_AMP_UA = 12.0
_DA_DEPOL_DRIVE_MS = 200.0


def test_da_inap_slow_inactivation_engages_under_depol_clamp(
    da_neuron: Neuron,
) -> None:
    """The sNaP_snc gate closes under sustained voltage clamp at −15 mV (#330).

    Direct mechanism check for #330: the Khaliq & Bean 2010 / Magistretti &
    Alonso 1999 slow inactivation gate baked into ``make_snc_inap_channel``
    must close significantly when the membrane is held depolarized.  Voltage
    clamp from a −75 mV hold (slow gate ≈ 0.94 available) to −15 mV for
    300 ms is enough time for the τ_floor ≈ 20 ms gate to settle below 5%
    availability.  Voltage clamp holds the membrane at a fixed depolarized
    level, which makes it a cleaner mechanism check than current clamp, where
    spikes and AHPs move the voltage the gate sees.
    """
    hold_ms, step_ms = 100.0, 300.0
    protocol = step_voltage(
        duration=hold_ms + step_ms,
        voltage_amplitude=-15.0,
        step_start=hold_ms,
        step_duration=step_ms,
        holding_voltage=-75.0,
    )
    result = simulate_voltage_clamp(da_neuron, protocol)
    sNaP_at_rest = float(result["sNaP_snc"][_ms_to_samples(hold_ms) - 1])
    assert sNaP_at_rest > 0.9, (
        f"sNaP_snc rest availability at −75 mV hold is unexpectedly low "
        f"({sNaP_at_rest:.3f}); the inactivation engagement check below "
        "would be meaningless if the gate were already partly closed."
    )
    sNaP_at_step_end = float(result["sNaP_snc"][-1])
    fraction_inactivated = 1.0 - sNaP_at_step_end / sNaP_at_rest
    assert fraction_inactivated > 0.5, (
        f"sNaP_snc did not meaningfully inactivate: rest={sNaP_at_rest:.3f}, "
        f"step end={sNaP_at_step_end:.3f}, "
        f"fraction inactivated={fraction_inactivated:.2f} (expected > 0.5)"
    )


def test_da_fast_na_slow_inactivation_engages_under_depol_clamp(
    da_neuron: Neuron,
) -> None:
    """The sNa_da gate closes under sustained voltage clamp at −15 mV (#330).

    Direct mechanism check for #330: the Khaliq & Bean 2010 slow voltage-
    dependent inactivation gate baked into ``make_dopaminergic_na_channel``
    must close significantly when the membrane is held depolarized.  Khaliq
    & Bean 2010 directly studied SNc DA neurons.  Voltage clamp at −15 mV
    is used (rather than current clamp) so the gate sees a fixed
    depolarized voltage instead of the spike and AHP cycle.
    """
    hold_ms, step_ms = 100.0, 300.0
    protocol = step_voltage(
        duration=hold_ms + step_ms,
        voltage_amplitude=-15.0,
        step_start=hold_ms,
        step_duration=step_ms,
        holding_voltage=-75.0,
    )
    result = simulate_voltage_clamp(da_neuron, protocol)
    sNa_at_rest = float(result["sNa_da"][_ms_to_samples(hold_ms) - 1])
    assert sNa_at_rest > 0.9, (
        f"sNa_da rest availability at −75 mV hold is unexpectedly low "
        f"({sNa_at_rest:.3f}); the inactivation engagement check below "
        "would be meaningless if the gate were already partly closed."
    )
    sNa_at_step_end = float(result["sNa_da"][-1])
    fraction_inactivated = 1.0 - sNa_at_step_end / sNa_at_rest
    assert fraction_inactivated > 0.5, (
        f"sNa_da did not meaningfully inactivate: rest={sNa_at_rest:.3f}, "
        f"step end={sNa_at_step_end:.3f}, "
        f"fraction inactivated={fraction_inactivated:.2f} (expected > 0.5)"
    )


def test_da_recovers_from_sustained_suprathreshold_drive(
    da_neuron: Neuron,
) -> None:
    """SNc DA settles below −50 mV after +12 µA/cm² × 200 ms drive (#330).

    The drive pushes the cell into depolarization block, and once it ends
    the cell must return to pacing rather than park above −50 mV in the last
    200 ms of the post-stimulus epoch.  This guards against the sNa_da and
    sNaP_snc gates, or their interaction with the rest of the channel
    cocktail, holding the cell in block after the drive is removed.
    """
    n_pre = _ms_to_samples(100.0)
    n_step = _ms_to_samples(_DA_DEPOL_DRIVE_MS)
    n_post = _ms_to_samples(700.0)
    current = np.concatenate(
        [
            np.zeros(n_pre),
            np.full(n_step, _DA_DEPOL_DRIVE_AMP_UA),
            np.zeros(n_post + 1),
        ]
    )
    result = simulate_current_clamp(da_neuron, current_external=current)
    tail = np.asarray(result["voltage"][-_ms_to_samples(200.0) :])
    mean_v = float(tail.mean())
    assert mean_v < -50.0, (
        f"SNc DA failed to recover from +12 µA/cm² × 200 ms; "
        f"mean V in last 200 ms = {mean_v:.2f} mV"
    )


def test_da_sNa_da_and_sNaP_snc_columns_present(da_neuron: Neuron) -> None:
    """``sNa_da`` and ``sNaP_snc`` columns appear in the simulation output.

    Direct check of the issue #330 acceptance criterion that both slow
    inactivation gating variables surface as named columns.  The SNc preset
    runs Cav1.3, SK, and Ih alongside the SNc-namespaced INaP_SNc; this
    test pins the SNc-specific gate naming (``sNa_da``, ``sNaP_snc``) so
    they cannot collide with the bare ``sNa``/``sNaP`` of other Na factories
    should a hypothetical preset combine them.
    """
    n_samples = _ms_to_samples(50.0) + 1
    zero_current = np.zeros(n_samples)
    result = simulate_current_clamp(da_neuron, current_external=zero_current)
    names = result.dtype.names or ()
    assert "sNa_da" in names, (
        f"Expected 'sNa_da' column for fast-Na slow inactivation; got {names!r}"
    )
    assert "sNaP_snc" in names, (
        f"Expected 'sNaP_snc' column for INaP_SNc slow inactivation; got {names!r}"
    )
    assert "pSNc" in names, (
        f"Expected 'pSNc' INaP_SNc activation column; got {names!r}.  Loss "
        "of this column would indicate a regression in INaP_SNc wiring."
    )
