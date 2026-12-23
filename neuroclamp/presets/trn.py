"""Thalamic reticular neuron preset factory."""

from typing import Any

from neuroclamp.calcium import CalciumDynamics
from neuroclamp.channels import (
    make_ih_channel,
    make_ikca_channel,
    make_k_leak_channel,
    make_na_leak_channel,
    make_trn_icat_channel,
    make_trn_k_channel,
    make_trn_na_channel,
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
        # Very low threshold with HP92 kinetics; 0.01 µA/cm² is safely subthreshold.
        SUBTHRESHOLD_RESPONSE: {
            "min_stimulus": 0.01,
            "max_stimulus": 0.01,
        },
        # TRN is a tonic pacemaker post-#308 retune (~10 Hz spontaneous from
        # v_rest = −80 mV with ICaT half-deinactivated), so within the 22 ms
        # ACTION_POTENTIAL window the cell fires several APs regardless of
        # injected current — there is no "single-AP" pulse for this preset.
        # Excluded from ``test_action_potential_preset`` via
        # ``_QUIESCENT_PRESET_NAMES`` because the strict "exactly 1 AP"
        # assertion does not apply to a pacemaker.  Stimulus parameters are
        # kept at the pre-#308 values (5 µA/cm² × 2 ms) so users still see a
        # stim-evoked perturbation on top of the spontaneous tonic train.
        ACTION_POTENTIAL: {
            "min_stimulus": 5.0,
            "max_stimulus": 5.0,
            "stimulus_duration": 2.0,
        },
        # Depolarizing step for sustained repetitive firing via ICaT;
        # 3 µA/cm² gives ≥5 spikes over 200 ms with HP92 kinetics.
        REPETITIVE_FIRING: {
            "min_stimulus": 3.0,
            "max_stimulus": 3.0,
            "stimulus_duration": 200.0,
        },
        # Low threshold with HP92 kinetics; 0–5 µA/cm² in 0.5 µA steps.
        FI_CURVE: {
            "max_stimulus": 5.0,
            "stimulus_step": 0.5,
            "stimulus_duration": 100.0,
        },
        # Autonomous pacemaker: a holding current gives the steps a steady
        # baseline to measure sag from.  −0.25 µA/cm² silences the cell at
        # ≈ −78 mV when the run starts from its held rest.  A hold weaker than
        # ≈ −0.165 lets it fire, and a stronger one shrinks and delays the
        # rebound burst.  These values are for the default 37 °C; at 32 °C and
        # below the cell fires through this hold and needs a stronger one.
        # Steps of −2.0 → −0.4 µA/cm² then reach ≈ −105 to −85 mV before
        # Ih-driven sag.  They last 1000 ms because Ih activates slowly: with
        # shorter steps the sag is smaller and the rebound weaker.  On release,
        # ICaT drives an LTS burst of ≈ 15 spikes after the strongest step,
        # falling to 2 after the weakest.  The first spike comes 36–67 ms after
        # release, so the default 50 ms rebound window counts only part of each
        # burst, and none of it after the weakest step.
        HYPERPOLARIZATION_STEPS: {
            "holding_current": -0.25,
            "pre_stimulus_duration": 100.0,
            "stimulus_duration": 1000.0,
            "post_stimulus_duration": 300.0,
            "min_stimulus": -2.0,
            "max_stimulus": -0.4,
            "stimulus_step": 0.4,
        },
        # Autonomous pacemaker: a small hyperpolarizing holding current
        # silences the tonic train during the chirp (mirrors a real ZAP
        # experiment under current-clamp hold).  −0.5 µA/cm² parks the cell
        # near −81 mV, slightly below v_rest = −80 mV — far enough to suppress
        # firing while still keeping ICaT partially de-inactivated; amp=0.25
        # keeps every chirp swing below the LTS threshold.
        FREQUENCY_RESPONSE: {
            "dc_offset": -0.5,
            "amplitude": 0.25,
        },
    },
    tau_ca_ms=_TAU_CA_MS,
    protocols=(
        IV_CURVE,
        NA_CHANNEL_ACTIVATION,
        STEADY_STATE_INACTIVATION,
        SUBTHRESHOLD_RESPONSE,
        REPETITIVE_FIRING,
        FI_CURVE,
    ),
)


def make_trn() -> Neuron:
    """Thalamic reticular neuron (Huguenard & Prince 1992, Bal & McCormick 1993).

    Single-compartment model (~15 µm soma, area_cm2=7e-6 cm²; C ≈ 7 pF).
    The preset reproduces the HP92 LTS-rebound multi-spike burst phenotype
    (5–15 Na⁺ spikes at 200–600 Hz) and autonomous tonic pacemaking at ~10 Hz
    (HP92 and Bal & McCormick 1993 report 1–15 Hz in slice).  v_rest=−80 mV
    is the configured initial condition; the cell rapidly leaves this point and
    settles into tonic firing.

    LTS burst mechanism:
        ICaT (``make_trn_icat_channel``, g=2.85 mS/cm²) produces a
        low-threshold Ca²⁺ spike plateau when ft is de-inactivated by prior
        hyperpolarization.  Ih (g=0.020 mS/cm²; Bal & McCormick 1993 report
        ≈0.025 for cat TRN) activates during the hyperpolarizing step and
        drives V across the LTS threshold on release — without Ih, passive
        relaxation does not overshoot the threshold and the LTS does not fire.
        IKCa (HP92, g=0.3 mS/cm²) converts ICaT-mediated Ca²⁺ entry into
        outward K⁺ current, generating the AHP after spikes during tonic firing
        and contributing to burst termination.

    ICaT factory and inactivation time constant:
        ``make_trn_icat_channel`` replaces the default cosh-shaped Destexhe
        (1994) ft tau with a sigmoid-shaped tau — small (~20 ms) at
        hyperpolarized V and large (~200 ms) at LTS-plateau V.  This sustains
        the LTS plateau long enough to support the 5–15 spike HP92 burst.
        ft_inf(V) is unchanged from Destexhe (1994).

    Na/K kinetics and temperature:
        Huguenard & Prince (1992) / Pospischil (2008) Traub-Miles Na⁺/K⁺
        kinetics (VT = −67 mV) replace the HH52 defaults.  HP92 channels were
        recorded at 36 °C; T_ref=309.15 K limits the runtime Q10 correction to
        ~1.12× (36→37 °C), preserving the published kinetics.  g_Na=50 mS/cm²
        and g_K=24 mS/cm² are explicit somatic densities that land every HP92
        tonic AP-shape metric (peak +10 to +45 mV; AHP −75 to −55 mV;
        half-width; threshold; firing rate) inside its band while preserving
        the 5–15 spike LTS burst at g_T=2.85 mS/cm².

    Na h-gate shift:
        The Na channel uses ``make_trn_na_channel(h_v_half_shift=5.0)`` to
        shift the inactivation h-gate V½ depolarized by 5 mV, accelerating
        Na⁺ recovery from inactivation at LTS-plateau voltages (≈ −30 to
        +5 mV) so the cell sustains full Na⁺ spikes on the rising LTS edge
        of REPETITIVE_FIRING.  m and n kinetics remain on the shared
        TRN_VT.  Biological motivation: TRN expresses a mix of NaV1.6 and
        NaV1.2 isoforms whose inactivation half-points differ by ~10 mV
        (Rush et al. 2005, J. Physiol. 564:803; Hatch et al. 2017,
        J. Neurosci. 37:1641); a 5 mV effective shift is well within the
        published isoform-mix variation.

    Passive properties:
        g_NaL=0.0066 / g_KL=0.0634 mS/cm² (total 0.07) gives τ_m ≈ 14.3 ms
        and R_in ≈ 14.3 kΩ·cm².  At v_rest=−80 mV the ft gate is near its
        half-inactivation point (ft_inf ≈ 0.50), favoring post-inhibitory
        rebound bursting.

    Known limitations:
        - Excluded from ``test_all_presets_stable_at_rest`` — autonomous
          oscillator with no stable zero-current equilibrium.

    References:
        - Huguenard & Prince (1992), J. Neurosci. 12:3804 (TRN biophysics;
          ICaT, IKCa; published g_KCa)
        - Bal & McCormick (1993), J. Physiol. 468:669 (Ih in cat TRN)
        - Destexhe et al. (1994), J. Neurophysiol. 72:803 (ICaT kinetics)
        - Pospischil et al. (2008), Biol. Cybern. 99:427, Table 2 (RE params)
        - Rush et al. (2005), J. Physiol. 564:803 (NaV1.6 vs NaV1.2 h V½,
          motivating the 5 mV ``h_v_half_shift``)
        - Hatch et al. (2017), J. Neurosci. 37:1641 (TRN NaV1.6/1.2 mix)

    Returns:
        Fully-configured :class:`~neuroclamp.Neuron` — ~15 µm soma
        (area_cm2=7e-6 cm²) with HP92/Pospischil Na/K core, TRN-tuned ICaT,
        IKCa, Ih, and tuned CalciumDynamics.
    """
    return Neuron(
        v_rest=-80.0,
        T_ref=309.15,
        channels=(
            make_trn_na_channel(g_max=50.0, h_v_half_shift=5.0),
            make_trn_k_channel(g_max=24.0),
            make_na_leak_channel(g_max=0.0066),
            make_k_leak_channel(g_max=0.0634),
            make_trn_icat_channel(g_max=2.85),
            make_ikca_channel(g_max=0.3),
            make_ih_channel(g_max=0.020),
        ),
        # Peak ca_i reaches ~12 µM under REPETITIVE_FIRING and ~3–15 µM under
        # HYPERPOLARIZATION_STEPS (LTS rebound burst) — physiologically
        # consistent with TRN somatic Ca during high-frequency burst trains
        # (Cueni et al. 2008, Nat. Neurosci. 11:683).  The elevated Ca is
        # load-bearing: lower alpha_ca collapses the burst phenotype because
        # IKCa (g_KCa=0.3 mS/cm²) cannot terminate the burst cleanly without
        # sufficient Ca²⁺ drive.  ``test_calcium_calibration.py`` uses a
        # TRN-specific 5–16 µM band: the REPETITIVE_FIRING peak here is the
        # transient buildup before IKCa AHPs and tau_ca extrusion bring it
        # back down, not a quasi-steady-state.
        calcium_dynamics=CalciumDynamics(
            alpha_ca=1.2e-5, tau_ca=_TAU_CA_MS, ca_rest=1e-4
        ),
        area_cm2=7e-6,
    )
