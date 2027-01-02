"""Behavioral tests for the Cortical Pyramidal neuron preset.

Verifies that the three auxiliary channel behaviors — voltage sag (Ih),
subthreshold amplification (INaP), and spike-frequency adaptation (IM) —
are present, that sag, rest and rheobase match recorded cells, and that the cell
does not fire spontaneously or on release from hyperpolarization.

Also pins the regular-spiking AP shape (half-width, peak, threshold, AHP)
against literature-cited tolerance bands from McCormick et al. (1985) and
Connors & Gutnick (1990).  All four shape bands are now satisfied with the
Pospischil Na + Mainen-Sejnowski Kv kinetic pair adopted in #311 (the
slower M-S Kv broadens the AP into the 1.0–2.5 ms half-width band that the
Pospischil Traub-Miles n^4 form alone could not reach).
"""

import dataclasses

import numpy as np
import pytest

from neuroclamp.analysis.ap_metrics import analyze_aps_from_result
from neuroclamp.clamp_simulations import simulate_current_clamp
from neuroclamp.constants import CORTICAL_PYRAMIDAL, SIM_SAMPLING_FREQ
from neuroclamp.neuron import Neuron
from neuroclamp.presets import make_cortical_pyramidal
from neuroclamp.starting_point import starting_state
from neuroclamp_agent import TargetReport, check_targets
from tests._stimuli import current_step
from tests.integration._ap_shape import assert_ap_shape

# ---------------------------------------------------------------------------
# Shared fixture and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def cp_neuron() -> Neuron:
    """Cortical Pyramidal neuron instance for all tests in this module."""
    return make_cortical_pyramidal()


def _count_action_potentials(voltage: np.ndarray, threshold: float = 0.0) -> int:
    """Count upward threshold crossings in a voltage trace.

    Args:
        voltage: 1-D array of membrane voltages in mV.
        threshold: Voltage threshold for AP detection in mV.

    Returns:
        Number of action potentials detected.
    """
    count = 0
    above = False
    for v in voltage:
        if v > threshold and not above:
            count += 1
            above = True
        elif v < threshold:
            above = False
    return count


def _ms_to_samples(ms: float) -> int:
    """Convert a duration in milliseconds to a sample count.

    Args:
        ms: Duration in milliseconds.

    Returns:
        Corresponding number of simulation samples.
    """
    return int(ms * SIM_SAMPLING_FREQ / 1000.0)


# ---------------------------------------------------------------------------
# Resting stability
# ---------------------------------------------------------------------------


def test_no_spontaneous_firing(cp_neuron: Neuron) -> None:
    """Neuron must not fire spontaneously with zero injected current.

    The inward currents near rest (Ih, INaP and the Na⁺ leak) must stay small
    enough for the K⁺ leak to hold the cell below threshold.
    """
    protocol = np.zeros(_ms_to_samples(200) + 1)
    result = simulate_current_clamp(cp_neuron, current_external=protocol)

    n_aps = _count_action_potentials(result["voltage"])
    assert n_aps == 0, (
        f"Expected no spontaneous APs, but detected {n_aps} "
        "(g_h, g_NaP or g_NaL may be too large)"
    )


# ---------------------------------------------------------------------------
# Ih: voltage sag on hyperpolarization
# ---------------------------------------------------------------------------


def test_voltage_sag_on_hyperpolarization(cp_neuron: Neuron) -> None:
    """Hyperpolarizing step current produces a depolarizing voltage sag.

    Ih is a hyperpolarization-activated inward cation current.  When a
    sustained negative current is injected, the membrane first hyperpolarizes
    to a peak, then Ih activates and partially depolarizes the cell back
    toward rest — the characteristic 'sag'.  Asserting that the steady-state
    voltage is more positive than the initial peak confirms Ih is active.
    """
    duration_ms = 300.0
    protocol = current_step(-5.0, pre_ms=50.0, stimulus_ms=duration_ms - 50.0)
    result = simulate_current_clamp(cp_neuron, current_external=protocol)
    voltage = result["voltage"]

    # Find the peak hyperpolarization during the step (after step onset).
    step_start_sample = _ms_to_samples(50)
    step_end_sample = _ms_to_samples(duration_ms)
    step_voltage = voltage[step_start_sample:step_end_sample]

    peak_hyperpolarization = float(step_voltage.min())

    # Steady-state: mean of the last 50 ms of the step.
    steady_state_start = _ms_to_samples(250)
    steady_state_voltage = float(voltage[steady_state_start:step_end_sample].mean())

    sag_amplitude = steady_state_voltage - peak_hyperpolarization
    assert sag_amplitude > 1.0, (
        f"Expected voltage sag > 1 mV from Ih activation, "
        f"got {sag_amplitude:.2f} mV "
        f"(peak={peak_hyperpolarization:.1f} mV, "
        f"steady-state={steady_state_voltage:.1f} mV)"
    )


def test_sag_and_rest_match_recorded_cells() -> None:
    """Sag and resting potential are both in the range of Kroon et al. (2019).

    Ih causes the sag and helps hold the resting potential up, so a change to
    either Ih or the leak can fix one and break the other.
    """
    report = check_targets(CORTICAL_PYRAMIDAL)
    assert isinstance(report, TargetReport)
    status = {r.metric: r.status for r in report.results}
    assert status["sag_ratio"] == "pass"
    assert status["resting_potential"] == "pass"


def test_rheobase_matches_recorded_cells() -> None:
    """The rheobase is in the range of Kroon et al. (2019).

    ``check_targets`` gives rheobase no verdict, because it depends on the cell's
    area, so the value is compared with the range here.  INaP and IM set it: too
    much INaP with too little IM makes the cell fire at too small a current.
    """
    report = check_targets(CORTICAL_PYRAMIDAL)
    assert isinstance(report, TargetReport)
    (rheobase,) = [r for r in report.results if r.metric == "rheobase"]
    assert rheobase.value is not None
    assert rheobase.low < rheobase.value < rheobase.high


def test_release_from_hyperpolarization_overshoots_without_a_spike(
    cp_neuron: Neuron,
) -> None:
    """After a strong negative step, Ih carries the cell past rest, below threshold.

    Ih that activated during the step is slow to close, so the membrane overshoots
    its resting potential.  Without Ih it does not.
    """
    no_ih = dataclasses.replace(
        cp_neuron,
        channels=tuple(c for c in cp_neuron.channels if c.name != "h"),
    )
    assert len(no_ih.channels) == len(cp_neuron.channels) - 1

    overshoot = {}
    for label, neuron in (("Ih", cp_neuron), ("no Ih", no_ih)):
        stimulus = current_step(-5.0, pre_ms=50.0, stimulus_ms=300.0, post_ms=300.0)
        result = simulate_current_clamp(
            neuron, stimulus, initial_state=starting_state(neuron)
        )
        voltage = result["voltage"]
        assert _count_action_potentials(voltage) == 0
        overshoot[label] = voltage[_ms_to_samples(350.0) :].max() - voltage[0]

    assert overshoot["Ih"] > 5.0
    assert overshoot["no Ih"] < 1.0


# ---------------------------------------------------------------------------
# INaP: subthreshold amplification
# ---------------------------------------------------------------------------


def test_subthreshold_amplification(cp_neuron: Neuron) -> None:
    """INaP carries inward current during subthreshold depolarizations.

    The persistent sodium current activates near resting potential and
    provides a depolarizing (inward, negative) current that amplifies small
    voltage excursions.  With a subthreshold depolarizing step, the INaP
    column in the simulation result should be negative throughout the step,
    confirming the channel is active and contributing to amplification.
    """
    protocol = current_step(
        # The rheobase of this preset is ~0.93 µA/cm²; 0.5 µA/cm² stays
        # comfortably subthreshold while still activating INaP enough to
        # test the inward-current assertion.
        0.5,
        pre_ms=50.0,
        stimulus_ms=100.0,
        post_ms=50.0,
    )
    result = simulate_current_clamp(cp_neuron, current_external=protocol)

    # Confirm the step remains subthreshold.
    step_start_sample = _ms_to_samples(50)
    step_end_sample = _ms_to_samples(150)
    peak_voltage = float(result["voltage"][step_start_sample:step_end_sample].max())
    assert peak_voltage < 0.0, (
        f"Step should be subthreshold, but voltage reached {peak_voltage:.1f} mV"
    )

    # INaP is an inward Na⁺ current: negative values mean depolarizing current.
    inap_during_step = result["INaP"][step_start_sample:step_end_sample]
    assert float(inap_during_step.max()) < 0.0, (
        f"Expected INaP to be inward (negative) during depolarization, "
        f"but max was {inap_during_step.max():.4f} µA/cm²"
    )
    # INaP magnitude should be physiologically non-trivial (> 0.1 µA/cm²).
    assert float(inap_during_step.min()) < -0.1, (
        f"INaP magnitude {abs(inap_during_step.min()):.4f} µA/cm² is too small "
        "to meaningfully amplify subthreshold inputs"
    )


# ---------------------------------------------------------------------------
# IM: spike-frequency adaptation
# ---------------------------------------------------------------------------


def test_spike_frequency_adaptation(cp_neuron: Neuron) -> None:
    """Sustained suprathreshold current produces increasing inter-spike intervals.

    IM is a slow, non-inactivating K⁺ current that accumulates during
    repetitive firing and progressively reduces excitability.  With a long
    suprathreshold step, the inter-spike intervals (ISIs) should grow over
    time as IM builds up — the mean of the last three ISIs must exceed the
    mean of the first three.
    """
    protocol = current_step(5.0, stimulus_ms=800.0)
    result = simulate_current_clamp(cp_neuron, current_external=protocol)
    voltage = result["voltage"]
    time = result["time"]

    # Collect spike times as upward zero-crossings.
    spike_times: list[float] = []
    above = False
    for t, v in zip(time, voltage):
        if v > 0.0 and not above:
            spike_times.append(float(t))
            above = True
        elif v < 0.0:
            above = False

    assert len(spike_times) >= 6, (
        f"Expected at least 6 spikes to compare ISIs, got {len(spike_times)}"
    )

    isis = np.diff(spike_times)
    mean_early_isi = float(isis[:3].mean())
    mean_late_isi = float(isis[-3:].mean())

    assert mean_late_isi > mean_early_isi, (
        f"Expected spike-frequency adaptation (late ISI > early ISI), "
        f"got early mean ISI={mean_early_isi:.2f} ms, "
        f"late mean ISI={mean_late_isi:.2f} ms"
    )


# ---------------------------------------------------------------------------
# Basic firing
# ---------------------------------------------------------------------------


def test_suprathreshold_fires_action_potentials(cp_neuron: Neuron) -> None:
    """Suprathreshold step current produces full-amplitude action potentials.

    Confirms that the Pospischil Na⁺/K⁺ kinetics and reduced auxiliary
    channel conductances still support normal action potential generation.
    """
    protocol = current_step(10.0, stimulus_ms=100.0)
    result = simulate_current_clamp(cp_neuron, current_external=protocol)
    voltage = result["voltage"]

    # AP peak must exceed +20 mV.
    assert float(voltage.max()) > 20.0, (
        f"AP peak {voltage.max():.1f} mV is below expected +20 mV"
    )

    # Repolarization must return below -50 mV after the peak.
    peak_idx = int(np.argmax(voltage))
    post_peak = voltage[peak_idx:]
    assert float(post_peak.min()) < -50.0, (
        f"Post-peak minimum {post_peak.min():.1f} mV — neuron did not repolarize"
    )

    # At least one AP must be detected.
    n_aps = _count_action_potentials(voltage)
    assert n_aps >= 1, f"Expected at least 1 AP, detected {n_aps}"


# ---------------------------------------------------------------------------
# AP shape — regular-spiking phenotype, McCormick et al. (1985);
# Connors & Gutnick (1990).  Each metric has its own test so future biology
# fixes can flip xfail markers one at a time without rewriting a single
# multi-assertion test.
# ---------------------------------------------------------------------------

# Suprathreshold step shared by the AP-shape battery: 7 µA/cm² for 2000 ms.
# This stimulus reliably produces over 100 APs across the step, giving a
# stable mean for half-width / peak / threshold / AHP without being so
# strong that it pins voltage at the Na⁺ reversal.  The 2000 ms duration is
# long enough for slow Na inactivation (sNa) and IM (slow K) to accumulate,
# lowering the mean AP peak voltage from the unadapted early-train value
# (~+45 mV) into the McCormick et al. (1985) RS-pyramidal range
# (+20 to +45 mV).
# The means depend on the firing rate: at weaker steps the peak is higher and
# the AHP deeper (+45.6 and −72.4 mV at 5 µA/cm²).
_AP_SHAPE_STEP_DURATION_MS = 2000.0
_AP_SHAPE_STEP_CURRENT = 7.0
_RS_REFERENCE = "McCormick et al. 1985 / Connors & Gutnick 1990"


@pytest.fixture
def cp_ap_shape_result(cp_neuron: Neuron):
    """AP-shape analysis of cortical pyramidal under the standard suprathreshold step.

    Cached per-test via the ``cp_neuron`` fixture so that each shape-band
    test does not re-run the simulation.
    """
    protocol = current_step(
        _AP_SHAPE_STEP_CURRENT, stimulus_ms=_AP_SHAPE_STEP_DURATION_MS
    )
    result = simulate_current_clamp(cp_neuron, current_external=protocol)
    return analyze_aps_from_result(result)


def test_cp_ap_threshold_in_rs_range(cp_ap_shape_result) -> None:
    """Mean AP threshold falls in the literature RS-pyramidal range.

    McCormick et al. (1985) report single-spike threshold around −55 to
    −40 mV for L5 regular-spiking pyramidal cells in slice.  The metric
    here is the *mean* threshold across a 2000 ms suprathreshold train
    (~120 spikes); the train-mean is intrinsically more positive than
    the single-spike threshold because slow K (IM) and — since #327 —
    slow Na inactivation (sNa, Fleidervish & Gutnick 1996) accumulate
    across the train, raising threshold for later spikes.  Upper edge
    widened to −35 mV to accept the ~3–5 mV positive drift from this
    biology while still excluding clearly pathological values.
    """
    assert_ap_shape(
        cp_ap_shape_result,
        reference=_RS_REFERENCE,
        threshold_mv=(-55.0, -35.0),
    )


def test_cp_ap_half_width_in_rs_range(cp_ap_shape_result) -> None:
    """Mean AP half-width matches the regular-spiking phenotype (1.0–2.5 ms).

    RS pyramidal APs at ~32–37 °C are markedly broader than fast-spiking
    interneuron APs.  Reaching the McCormick et al. (1985) band of 1.0+ ms
    required swapping the Pospischil Traub-Miles n^4 delayed rectifier for
    the high-threshold, slow-deactivation Mainen-Sejnowski (1996) Kv
    channel as the sole K conductance, with Q10 = 1.0 to match the slice
    recording temperatures used by McCormick (issue #311).
    """
    assert_ap_shape(
        cp_ap_shape_result,
        reference=_RS_REFERENCE,
        half_width_ms=(1.0, 2.5),
    )


def test_cp_ap_peak_voltage_in_rs_range(cp_ap_shape_result) -> None:
    """Mean AP peak voltage falls within the RS-pyramidal range (+20 to +45 mV)."""
    assert_ap_shape(
        cp_ap_shape_result,
        reference=_RS_REFERENCE,
        peak_mv=(20.0, 45.0),
    )


def test_cp_ap_ahp_depth_in_rs_range(cp_ap_shape_result) -> None:
    """Mean AHP depth falls within the RS-pyramidal range (−50 to −70 mV)."""
    assert_ap_shape(
        cp_ap_shape_result,
        reference=_RS_REFERENCE,
        ahp_mv=(-70.0, -50.0),
    )


def test_cp_single_ap_repolarizes_cleanly(cp_neuron: Neuron) -> None:
    """A single AP peaks during the step and repolarizes within 5 ms.

    Drives a single AP with the UI ACTION_POTENTIAL protocol (3 µA/cm² ×
    15 ms) and asserts that the AP peaks before the step ends and that within
    5 ms after the peak the voltage has
    dropped below −52 mV.  Regular-spiking neocortical pyramidal APs are
    ~1–2 ms half-width followed by a fast AHP to roughly −55 to −70 mV
    within a few ms (McCormick et al. 1985, J. Neurophysiol. 54:782;
    Connors & Gutnick 1990, Trends Neurosci. 13:99; Bean 2007, Nat. Rev.
    Neurosci. 8:451, Fig. 2 — cortical pyramidal single APs return below
    threshold within ~2–4 ms).  −52 mV is a conservative bound just below
    the −50 mV resting/threshold band so a single weakly-driven AP with a
    shallow fAHP still clears it; a long plateau hanging at ~−30 mV after
    the spike would mean a window current is dominating repolarization — a
    pathology the mean half-width and AHP-depth metrics do not catch
    (half-width is measured at the spike midpoint, which the trace can
    cross cleanly even when V parks at −30 mV afterward; cf. SNc DA,
    PR #318).
    """
    pre_ms, stim_ms, post_ms = 10.0, 15.0, 60.0
    total_samples = _ms_to_samples(pre_ms + stim_ms + post_ms) + 1
    current = np.zeros(total_samples)
    pre_n = _ms_to_samples(pre_ms)
    stim_n = _ms_to_samples(stim_ms)
    current[pre_n : pre_n + stim_n] = 3.0
    result = simulate_current_clamp(cp_neuron, current_external=current)
    t = np.asarray(result["time"])
    v = np.asarray(result["voltage"])

    peak_idx = int(np.argmax(v))
    peak_t = float(t[peak_idx])
    assert pre_ms < peak_t < pre_ms + stim_ms
    after_mask = (t > peak_t) & (t <= peak_t + 5.0)
    v_after = v[after_mask]
    assert v_after.size > 0, "post-peak window is empty"
    min_v = float(np.min(v_after))
    assert min_v < -52.0, (
        f"AP plateau detected: V never falls below −52 mV in 5 ms after the "
        f"peak (min V = {min_v:.2f} mV at peak={peak_t:.2f} ms).  "
        f"Reference: {_RS_REFERENCE}; Bean 2007."
    )


# ---------------------------------------------------------------------------
# Slow Na inactivation engagement and depol-block recovery — issue #327.
# ---------------------------------------------------------------------------


def test_cp_inap_slow_inactivation_engages_during_drive(cp_neuron: Neuron) -> None:
    """The sNaP gate closes during +12 µA/cm² × 200 ms drive (#327 mechanism).

    Direct mechanism check for #327: the Magistretti & Alonso 1999 slow
    inactivation gate added to ``make_inap_channel`` must be doing real
    work during sustained suprathreshold drive.  By the end of the step,
    sNaP should have lost at least half its rest availability so the
    persistent Na⁺ contribution to the depol-block plateau is suppressed.
    """
    n_pre = _ms_to_samples(100.0)
    n_step = _ms_to_samples(200.0)
    n_post = _ms_to_samples(50.0)
    current = np.concatenate(
        [
            np.zeros(n_pre),
            np.full(n_step, 12.0),
            np.zeros(n_post + 1),
        ]
    )
    result = simulate_current_clamp(cp_neuron, current_external=current)
    sNaP_at_rest = float(result["sNaP"][n_pre - 1])
    sNaP_at_step_end = float(result["sNaP"][n_pre + n_step - 1])
    fraction_inactivated = 1.0 - sNaP_at_step_end / sNaP_at_rest
    assert fraction_inactivated > 0.5, (
        f"sNaP did not meaningfully inactivate: rest={sNaP_at_rest:.3f}, "
        f"step end={sNaP_at_step_end:.3f}, "
        f"fraction inactivated={fraction_inactivated:.2f} (expected > 0.5)"
    )


def test_cp_fast_na_slow_inactivation_engages_during_drive(
    cp_neuron: Neuron,
) -> None:
    """The sNa12 gate (fast Na slow inactivation) closes during +12 µA/cm² × 200 ms.

    Direct mechanism check for #327: the Fleidervish & Gutnick 1996 slow
    voltage-dependent inactivation gate baked into ``make_nav12_channel``
    must lose at least half its rest availability by the end of a sustained
    suprathreshold step, abolishing the residual fast-Na h-tail that would
    otherwise pin the cell on a depolarization plateau.
    """
    n_pre = _ms_to_samples(100.0)
    n_step = _ms_to_samples(200.0)
    n_post = _ms_to_samples(50.0)
    current = np.concatenate(
        [
            np.zeros(n_pre),
            np.full(n_step, 12.0),
            np.zeros(n_post + 1),
        ]
    )
    result = simulate_current_clamp(cp_neuron, current_external=current)
    sNa_at_rest = float(result["sNa12"][n_pre - 1])
    sNa_at_step_end = float(result["sNa12"][n_pre + n_step - 1])
    fraction_inactivated = 1.0 - sNa_at_step_end / sNa_at_rest
    assert fraction_inactivated > 0.5, (
        f"sNa12 did not meaningfully inactivate: rest={sNa_at_rest:.3f}, "
        f"step end={sNa_at_step_end:.3f}, "
        f"fraction inactivated={fraction_inactivated:.2f} (expected > 0.5)"
    )


def test_cp_recovers_from_sustained_suprathreshold_drive(
    cp_neuron: Neuron,
) -> None:
    """Cortical pyramidal repolarizes after +12 µA/cm² × 200 ms (#327 regression).

    Without slow Na inactivation the cell can hang on a depol-block
    plateau under sustained drive.  With sNaP (Magistretti & Alonso 1999,
    baked into ``make_inap_channel``) and Nav1.2 sNa12 (Fleidervish &
    Gutnick 1996, baked into ``make_nav12_channel``), the cell must
    escape the plateau within the post-stim window and settle below
    −50 mV during the last 200 ms of a 700 ms post-stimulus epoch.
    """
    n_pre = _ms_to_samples(100.0)
    n_step = _ms_to_samples(200.0)
    n_post = _ms_to_samples(700.0)
    current = np.concatenate(
        [
            np.zeros(n_pre),
            np.full(n_step, 12.0),
            np.zeros(n_post + 1),
        ]
    )
    result = simulate_current_clamp(cp_neuron, current_external=current)
    tail = np.asarray(result["voltage"][-_ms_to_samples(200.0) :])
    mean_v = float(tail.mean())
    assert mean_v < -50.0, (
        f"Cortical pyramidal failed to recover from +12 µA/cm² × 200 ms; "
        f"mean V in last 200 ms = {mean_v:.2f} mV"
    )
