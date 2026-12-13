"""Substantia nigra dopaminergic neuron preset factory."""

from typing import Any

from neuroclamp.calcium import CalciumDynamics
from neuroclamp.channels import (
    make_cav13_channel,
    make_dopaminergic_k_channel,
    make_dopaminergic_na_channel,
    make_ican_channel,
    make_icat_channel,
    make_ih_channel,
    make_k_leak_channel,
    make_na_leak_channel,
    make_sk_channel,
    make_snc_inap_channel,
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
_TAU_CA_MS: float = 124.0

# Protocols lengthened by with_calcium_decay_tails show enough of the Ca²⁺
# decay after the stimulus to measure its τ.  Protocols whose longer tail
# would only add spontaneous or rebound spikes are left unchanged.
PROTOCOL_ADJUSTMENTS: dict[str, dict[str, Any]] = with_calcium_decay_tails(
    {
        # Subthreshold: Canavier/Komendantov kinetics (VT=-67 mV) put the
        # firing threshold for a 30 ms step near 0.17 µA/cm²; 0.1 µA/cm² stays
        # below it and depolarizes the cell by about 6 mV.
        SUBTHRESHOLD_RESPONSE: {
            "min_stimulus": 0.1,
            "max_stimulus": 0.1,
        },
        # A 5 ms step evokes one AP from about 1 µA/cm² up to at least
        # 20 µA/cm²; 4 µA/cm² is well above threshold.  The next spontaneous
        # AP follows about 200 ms later, inside the Ca²⁺ decay tail.
        ACTION_POTENTIAL: {
            "min_stimulus": 4.0,
            "max_stimulus": 4.0,
            "stimulus_duration": 5.0,
        },
        # SNc DA pacemaker: 0.3 µA/cm² × 3000 ms gives about 16 APs.  Duration
        # must stay > 180 ms (the base REPETITIVE_FIRING preset) — see
        # test_neuron_protocol_adjustments_change_stimulus_duration.
        REPETITIVE_FIRING: {
            "min_stimulus": 0.3,
            "max_stimulus": 0.3,
            "stimulus_duration": 3000.0,
        },
        # 0 → 12 µA/cm² in 1.5 µA/cm² steps of 200 ms spans tonic firing
        # (0–4.5 µA/cm²) and depolarization block after a single AP, with
        # damped oscillations well below 0 mV (≥ 6 µA/cm²).
        FI_CURVE: {
            "max_stimulus": 12.0,
            "stimulus_step": 1.5,
            "stimulus_duration": 200.0,
        },
        # The leak alone gives R_in ≈ 25 kΩ·cm² (500 MΩ); −4 → −1 µA/cm²
        # (−200 to −50 pA) gives peaks of −108 to −90 mV with Ih-driven sag
        # of about 2–23 mV.  On release, Ih and the de-inactivated T-type Ca²⁺
        # current drive two rebound spikes after the −4 to −2 µA/cm² steps.
        HYPERPOLARIZATION_STEPS: {
            "min_stimulus": -4.0,
            "max_stimulus": -1.0,
            "stimulus_step": 1.0,
        },
        # Autonomous pacemaker: a hyperpolarizing holding current is required
        # to silence tonic firing during the chirp (mirrors a real ZAP
        # experiment under current-clamp hold).  −2 µA/cm² holds the cell at
        # ≈ −75 mV, below the INaP/Cav1.3 oscillator window; amp=0.25 keeps
        # the response in the linear regime.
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
        REPETITIVE_FIRING,
        FI_CURVE,
    ),
)


def make_dopaminergic() -> Neuron:
    """Substantia nigra pars compacta dopaminergic neuron (Putzier+Drion).

    Single-compartment somatic model (~20 µm soma, area_cm2=50e-6 cm²;
    C ≈ 50 pF, R_in ≈ 500 MΩ, τ_m ≈ 25 ms — matching Wolfart et al. 2001
    and Lacey et al. 1989).  The preset reproduces autonomous tonic pacemaking
    at about 5 Hz, inside the in-vitro SNc DA band of 1–8 Hz.

    No stable resting state:
        At default settings the zero-current point (≈ −67.5 mV, with Ca²⁺
        at ≈ 0.25 µM) is unstable, so the cell paces from any starting state.
        The preset starts there, so its first spike follows a normal
        pacemaker ramp.  Lowering the INaP_SNc conductance to about
        0.013 mS/cm² or less gives a stable rest at which the cell stays
        silent, like the hyperpolarized silent mode of real SNc neurons under
        inhibition.

    Pacemaking mechanism:
        Drion et al. (2011) showed that Cav1.3 and INaP_SNc are
        interchangeable negative-slope conductances; both are required for a
        faithful model.  Pacemaking proceeds as:

        1. INaP_SNc (V½ = −65 mV) initiates the subthreshold depolarizing
           ramp from the AHP; Cav1.3 (V½ = −31.1 mV) takes over near
           threshold.
        2. An AP fires.  N-type (Cav2.2) and T-type (Cav3) Ca²⁺ currents
           open during the spike and, with Cav1.3, raise ca_i by about
           0.3 µM per AP (α_ca = 6e-6 mM·cm²/µA), close to the 0.29 µM
           measured in SNc somata (Foehring et al. 2009).
        3. The Komendantov Kdr repolarizes the spike to about −57 mV within
           3 ms.  SK (K_d = 0.3 µM, Hill n=4, g=0.16 mS/cm²) then holds the
           cell near a trough of about −85 mV.
        4. ca_i decays (τ_ca = 124 ms, as measured by Foehring et al. 2009)
           and the INaP_SNc + Cav1.3 ramp resumes.  The cycle repeats at
           about 5 Hz.

        Because τ_ca is close to the 200 ms interspike interval, ca_i does
        not return to rest between spikes: the Cav1.3 and T-type window
        currents and the summed spike transients hold it near 0.25 µM.  SK
        peaks in the first 10 ms after a spike and settles by the trough,
        about 40 ms later, to a nearly constant outward current that lasts
        through the ramp to the next spike.  That tonic SK current sets both
        the trough and the interspike interval.  At the 100 nM Ca²⁺ floor SK
        is about 1 % open.

        SK reads the single Ca²⁺ pool, which Cav1.3, N- and T-type channels
        all fill, so the cell keeps pacing when Cav1.3 is blocked, as SNc
        neurons do under L-type block (Guzman et al. 2009).  Pacing stays
        regular with Ih or Cav1.3 blocked.  In SNc neurons SK is activated
        mainly by T-type Ca²⁺ (Wolfart & Roeper 2002); a single pool
        cannot express that selectivity.

        The N- and T-type channels reuse the library's generic N-type
        kinetics and the Destexhe et al. (1994) thalamic T-type kinetics,
        not fits to SNc Cav2.2 and Cav3 recordings.

    Na/K kinetics and temperature:
        Canavier (1999) / Komendantov (2004) kinetics (VT = −67 mV) replace
        the HH52 defaults.  Q10=1.0 with T_ref=308.15 K (35 °C) holds the
        rate constants at the published Komendantov reference temperature.
        Repolarization is carried by the Komendantov Kdr; IM and M-S Kv are
        excluded as cortical-specific channels inappropriate for SNc DA.

    Slow Na inactivation:
        ``make_dopaminergic_na_channel`` carries a cumulative slow Na gate
        (sNa_da; Khaliq & Bean 2010; Tucker et al. 2012) and
        ``make_snc_inap_channel`` carries a slow INaP gate (sNaP_snc;
        Magistretti & Alonso 1999, V½ tuned to the Drion 2011 SNc fit).

    Depolarization block:
        Sustained drive above about 3 µA/cm² shrinks the spikes, and about
        5 µA/cm² (250 pA) for 1 s holds the cell near −55 mV without full
        APs.  Recorded SNc DA neurons enter block from about 100 pA (Tucker
        et al. 2012); the model needs more drive because it lacks the
        dendritic Na⁺ inactivation that contributes to block in real cells
        (#323).

    Known limitations:
        AP half-width (about 1.1 ms) is narrower than in typical SNc DA
        recordings, and the interspike trough (≈ −85 mV) is deeper than
        recorded troughs (−55 to −65 mV in rat, Lacey et al. 1989; about −74 mV
        in mouse, Haddjeri-Hopkins et al. 2021).  Because SK is tonic through
        most of the interval, a smaller SK gives a shallower trough only with
        faster pacing.

        The preset omits the Kv4.3 A-type K⁺ current that SNc DA neurons carry
        (Liss et al. 2001; Haddjeri-Hopkins et al. 2021).  With the kinetics of
        :func:`~neuroclamp.channels.make_snc_kv4_channel`, it acts mainly
        during the spike in this single compartment.  At its default
        conductance, spikes peak near 0 mV, the half-width falls to 0.6 ms
        (Kv4.3 knockout widens recorded spikes only from 1.29 to 1.40 ms) and
        pacing speeds up to about 6.5 Hz, whereas Kv4.3 knockout neurons fire
        about twice as fast as wild type.  Shifting the Kv4.3 activation V½ to
        subthreshold voltages, or driving SK with T-type Ca²⁺ alone, gives a
        recorded-like trough and rate only in narrow parameter windows that a
        10 % change of one conductance leaves.  Both may need a multicompartment
        model (#472).

    References:
        - Putzier, Kullmann & Roeper (2009), J. Neurosci. 29:15414 (Cav1.3
          drives SNc pacemaking)
        - Drion, Massotte, Sepulchre & Seutin (2011), PLOS Comput. Biol.
          7:e1002050 (Cav1.3 + INaP both required)
        - Komendantov et al. (2004), J. Neurophysiol. 91:346 (Na/K kinetics)
        - Wolfart, Neuhoff, Franz & Roeper (2001), J. Neurosci. 21:3443 (SK)
        - Tucker, Huertas, Horn et al. (2012), J. Neurophysiol. 108:288
          (depol-block onset ~100 pA)
        - Khaliq & Bean (2010), J. Neurosci. 30:7558 (slow Na inactivation,
          SNc DA)
        - Grace & Bunney (1984), J. Neurosci. 4:2877 (1–5 Hz in vitro)
        - Lacey, Mercuri & North (1989), J. Physiol. 415:55 (interspike V
          trough −55 to −65 mV)
        - Foehring, Zhang, Lee & Callaway (2009), J. Neurophysiol. 102:2326
          (somatic Ca²⁺ decay τ and single-AP transient)
        - Guzman, Sánchez-Padilla, Chan et al. (2009), J. Neurosci.
          29:11011 (pacemaking persists under L-type block)
        - Wolfart & Roeper (2002), J. Neurosci. 22:3404 (T-type Ca²⁺ and
          SK coupling in SNc DA neurons)
        - Liss, Franz, Sewing et al. (2001), EMBO J. 20:5715 (Kv4.3 A-type
          current sets SNc pacemaker frequency)
        - Haddjeri-Hopkins, Tapia, Ramirez-Franco et al. (2021), eNeuro
          8:ENEURO.0207-21.2021 (Kv4.3 knockout and SNc A-current kinetics)

    Returns:
        Fully-configured :class:`~neuroclamp.Neuron` — ~20 µm soma
        (area_cm2=50e-6 cm²) with Komendantov Na/K core, slow Na inactivation,
        Cav1.3/N-type/T-type Ca²⁺, SK, INaP_SNc and Ih auxiliary channels, and
        CalciumDynamics matched to SNc somatic recordings.
    """
    return Neuron(
        v_rest=-67.5,
        Q10=1.0,
        T_ref=308.15,
        channels=(
            make_dopaminergic_na_channel(g_max=8.0),
            make_dopaminergic_k_channel(g_max=1.8),
            make_na_leak_channel(g_max=0.0046),
            make_k_leak_channel(g_max=0.0354),
            make_cav13_channel(g_max=0.034),
            make_ican_channel(g_max=0.275),
            make_icat_channel(g_max=0.286),
            make_sk_channel(g_max=0.16),
            make_snc_inap_channel(g_max=0.03),
            make_ih_channel(g_max=0.20),
        ),
        calcium_dynamics=CalciumDynamics(
            alpha_ca=6.0e-6, tau_ca=_TAU_CA_MS, ca_rest=1e-4, ca_init=2.5e-4
        ),
        area_cm2=50e-6,
    )
