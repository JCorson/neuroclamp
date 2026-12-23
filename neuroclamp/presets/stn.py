"""Subthalamic nucleus pacemaker preset factory."""

from typing import Any

from neuroclamp.calcium import CalciumDynamics
from neuroclamp.channels import (
    make_ical_channel,
    make_icat_channel,
    make_ih_channel,
    make_ika_channel,
    make_ikca_channel,
    make_ikv31_channel,
    make_inap_channel,
    make_k_leak_channel,
    make_katp_channel,
    make_stn_na_channel,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    REPETITIVE_FIRING,
    STEADY_STATE_INACTIVATION,
    SUBTHRESHOLD_RESPONSE,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets._calcium_tail import with_calcium_decay_tails

#: Ca²⁺ removal time constant (ms), shared by the calcium dynamics and the
#: post-stimulus tails that leave room to measure the Ca²⁺ decay.
_TAU_CA_MS: float = 20.0

# Protocols lengthened by with_calcium_decay_tails show enough of the Ca²⁺
# decay after the stimulus to measure its τ.  Protocols whose longer tail
# would only add spontaneous or rebound spikes are left unchanged.
PROTOCOL_ADJUSTMENTS: dict[str, dict[str, Any]] = with_calcium_decay_tails(
    {
        # Very low threshold (~0.27 µA/cm²); keep subthreshold well below it.
        SUBTHRESHOLD_RESPONSE: {
            "min_stimulus": 0.15,
            "max_stimulus": 0.15,
        },
        # 2 µA/cm² at 5 ms evokes a single AP; default 30 ms produces 5.
        ACTION_POTENTIAL: {
            "min_stimulus": 2.0,
            "max_stimulus": 2.0,
            "stimulus_duration": 5.0,
        },
        # Depolarizing bias on top of the autonomous tonic train.  At
        # +2 µA/cm² the cell fires at ~36 Hz (top of the Bevan & Wilson
        # 1999 5–50 Hz autonomous range); 200 ms is long enough to
        # comfortably exceed the ≥5 spike requirement of
        # test_repetitive_firing_preset.
        REPETITIVE_FIRING: {
            "min_stimulus": 2.0,
            "max_stimulus": 2.0,
            "stimulus_duration": 200.0,
        },
        # Very low threshold; fine-grained 0 → 5 µA/cm² range with 0.5 steps
        # to capture the abrupt onset of firing.
        FI_CURVE: {
            "max_stimulus": 5.0,
            "stimulus_step": 0.5,
            "stimulus_duration": 200.0,
        },
        # Steps of the base range (−10 → −2 µA/cm²) from a holding current.
        # Free-running, the cell fires every ≈ 94 ms and ramps between spikes,
        # so it has no baseline to measure sag from.  −2 µA/cm² silences it at
        # ≈ −69 mV.  Very high ICaT conductance (g=5.0 mS/cm²) drives
        # post-inhibitory rebound spikes on step release, and Ih (g=1.0 mS/cm²)
        # adds a depolarizing overshoot.
        HYPERPOLARIZATION_STEPS: {
            "holding_current": -2.0,
        },
        # Autonomous pacemaker: a hyperpolarizing holding current silences
        # tonic firing during the chirp (mirrors a real ZAP experiment under
        # current-clamp hold).  −2 µA/cm² holds the cell at ≈ −69 mV (below
        # the INaP-driven oscillator window); amp=0.25 keeps the response in
        # the linear regime.
        FREQUENCY_RESPONSE: {
            "dc_offset": -2.0,
            "amplitude": 0.25,
        },
    },
    tau_ca_ms=_TAU_CA_MS,
    protocols=(
        IV_CURVE,
        NA_CHANNEL_ACTIVATION,
        STEADY_STATE_INACTIVATION,
        ACTION_POTENTIAL,
    ),
)


def make_stn() -> Neuron:
    """Subthalamic nucleus pacemaker (Otsuka 2004, Wigmore & Lacey 2000).

    Single-compartment model (~15 µm soma, area_cm2=7e-6 cm²; C ≈ 7 pF).
    The preset reproduces autonomous tonic pacemaking at ~11 Hz (Bevan &
    Wilson 1999 report 5–50 Hz in slice; ISI CV ≈ 0.05–0.15 per Hallworth,
    Wilson & Bevan 2003) and a conditional post-inhibitory rebound burst mode
    driven by ICaT.

    Pacemaking mechanism:
        INaP (g=0.05 mS/cm²) provides a persistent Na⁺ window current that
        destabilizes any rest near −60 mV.  Ih (g=1.0 mS/cm²) activates
        during the AHP and drives slow depolarization back to threshold,
        sustaining regular autonomous firing.  v_rest=−60 mV is the simulation
        starting point; this cell has no stable zero-current resting potential.
        Only a pure-K⁺ leak (g_KL=0.04 mS/cm²) is wired in; the Na-leak channel
        is omitted entirely so that I_total at rest is not pinned to zero,
        which lets the pacemaking oscillator operate freely.

    IKv3.1 delayed rectifier:
        IKv3.1 (Erisir 1999, V½ = −12.4 mV, n², τ_floor=0.2 ms) is the sole
        delayed rectifier.  Wigmore & Lacey (2000) directly characterized the
        dominant somatic K current in rat STN as Kv3.1-like (V½ near −13 mV,
        threshold ≈ −38 mV) and concluded it enables high-frequency spike
        trains.  The HH-style core ``"K"`` channel is omitted from the
        preset's ``channels`` tuple entirely (#320).

    Burst mode (conditional):
        Prominent ICaT (g=5.0 mS/cm²) supports post-inhibitory rebound bursts
        when sufficient prior hyperpolarization de-inactivates the ft gate.
        On release, ICaT and Ih together drive a high-frequency burst before
        IKCa repolarizes the cell back to tonic mode.  Burst mode can also be
        triggered by NMDA-receptor activation (Beurrier et al. 1999); NMDA is
        not modeled here, so burst mode is only reachable via a
        hyperpolarizing-step-and-release protocol.

    Depolarization-block recovery:
        Three complementary mechanisms cooperate to repolarize the cell after
        sustained suprathreshold drive:

        1. INaP slow inactivation (sNaP, via ``make_inap_channel``) — removes
           >70 % of the persistent Na⁺ window current at the plateau.
        2. Fast-Na slow inactivation (sNa, via ``make_stn_na_channel``) —
           closes the residual fast-Na h-tail at the depolarized plateau
           (Otsuka 2004 h_inf ≈ 1 % at −15 mV; Do & Bean 2003 established
           slow Na inactivation in STN directly).
        3. K_ATP (Stanford & Lacey 1996; Bevan & Wilson 1999; Hahn &
           McIntyre 2010) via ``make_katp_channel(g_max=0.5)`` — a
           voltage-driven slow-activation proxy (V½ = −25 mV, τ ≈ 400 ms)
           for the metabolically gated Kir6.x channel.  Subthreshold
           availability is < 2 %, so autonomous pacemaking is unaffected.

    Zero-current points:
        The steady-state current is zero at three voltages in [−100, −20] mV
        (near −65.9, −60.4 and −37.1 mV), and all three are unstable: the
        cell is an autonomous oscillator with no resting potential.

    References:
        - Otsuka et al. (2004), J. Neurophysiol. 92:255 (Na kinetics)
        - Bevan & Wilson (1999), J. Neurosci. 19:7617 (pacemaking, K_ATP role)
        - Hallworth, Wilson & Bevan (2003), J. Neurosci. 23:7525 (ISI regularity)
        - Beurrier et al. (1999), J. Neurosci. 19:599 (NMDA burst mode)
        - Do & Bean (2003), Neuron 39:109 (STN INaP, slow Na inactivation)
        - Magistretti & Alonso (1999), J. Gen. Physiol. 114:491 (INaP)
        - Fleidervish & Gutnick (1996), J. Physiol. 493:83 (slow Na
          inactivation, cortical pyramidal)
        - Mickus, Jung & Spruston (1999), Biophys. J. 76:846 (slow Na
          inactivation, CA1 pyramidal)
        - Stanford & Lacey (1996), J. Neurophysiol. 75:1714 (K_ATP in STN)
        - Hahn & McIntyre (2010), J. Comput. Neurosci. 28:425 (STN model
          with K_ATP)
        - Wigmore & Lacey (2000), J. Physiol. 527:493 (Kv3-like K in STN)
        - Erisir et al. (1999), J. Neurophysiol. 82:2476 (Kv3.1 kinetics)
        - Zhou & Lee (2011), Neuroscience 195:14 (Kv3 in BG output neurons)

    Returns:
        Fully-configured :class:`~neuroclamp.Neuron` — ~15 µm soma
        (area_cm2=7e-6 cm²) with Otsuka Na/K core, IKv3.1, ICaT/ICaL/IKa/
        IKCa/INaP/Ih/K_ATP auxiliary channels, and tuned CalciumDynamics.
    """
    return Neuron(
        v_rest=-60.0,
        Na_out=145.0,
        K_out=5.0,
        Q10=1.0,
        T_ref=308.15,
        channels=(
            make_stn_na_channel(g_max=14.0),
            # K-leak only — no Na-leak, no HH-style core K (Kv3.1 is the
            # delayed rectifier).  See preset docstring for rationale.
            make_k_leak_channel(g_max=0.04),
            make_icat_channel(g_max=5.0),
            make_ical_channel(g_max=0.5),
            make_ika_channel(g_max=3.0),
            make_ikca_channel(g_max=1.0),
            make_ih_channel(g_max=1.0),
            make_inap_channel(g_max=0.05),
            make_ikv31_channel(g_max=1.0),
            make_katp_channel(g_max=0.5),
        ),
        # ICaT g=5.0 mS/cm² is the largest Ca conductance in any preset; low
        # alpha_ca=1.1e-5 compensates for the high Ca influx per spike, keeping
        # peak ca_i ≤ 5 µM.  ca_init is a non-equilibrium Ca²⁺ starting guess
        # (the oscillator is never truly at rest).
        calcium_dynamics=CalciumDynamics(
            alpha_ca=1.1e-5, tau_ca=_TAU_CA_MS, ca_rest=1e-4, ca_init=7.325e-4
        ),
        area_cm2=7e-6,
    )
