"""Thalamocortical relay neuron preset factory."""

from typing import Any

from neuroclamp.calcium import CalciumDynamics
from neuroclamp.channels import (
    make_ih_channel,
    make_k_leak_channel,
    make_thalamic_relay_icat_channel,
    make_thalamic_relay_k_channel,
    make_thalamic_relay_na_channel,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    FI_CURVE,
    FREQUENCY_RESPONSE,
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
        # Burst-mode TC has a very low rheobase (~0.012 µA/cm²) because the
        # slow-inactivating ICaT (issue #287) and reduced g_K (=10) combine to
        # amplify any depolarization through the LTS.  0.01 µA/cm² stays below
        # threshold while still giving a visible voltage deflection.  The
        # subthreshold margin is narrow: any stimulus ≥ ~0.05 µA/cm² already
        # crosses LTS threshold and fires an AP, so a UI user nudging this
        # value upward will hit threshold within a few clicks.
        SUBTHRESHOLD_RESPONSE: {
            "min_stimulus": 0.01,
            "max_stimulus": 0.01,
        },
        # 8 µA/cm² × 0.5 ms evokes a single AP under the retuned (g_Na=45,
        # g_K=10) preset (#307).  Excitability rose with the lower g_K, so
        # the previous 20 µA/cm² × 2.5 ms now triggers an LTS-coupled
        # rebound spike on top of the primary AP.  Shortening the pulse to
        # 0.5 ms narrows the de-inactivation window for ICaT enough that
        # only a single AP fires.
        ACTION_POTENTIAL: {
            "min_stimulus": 8.0,
            "max_stimulus": 8.0,
            "stimulus_duration": 0.5,
        },
        # 8 µA/cm² drives sustained tonic firing via T-type Ca²⁺ and Ih
        # over 200 ms (≥52 spikes).
        REPETITIVE_FIRING: {
            "min_stimulus": 8.0,
            "max_stimulus": 8.0,
            "stimulus_duration": 200.0,
        },
        # Sustained-firing threshold falls in the low-µA/cm² range; 1 µA/cm²
        # steps over [0, 10] resolve the FI relation cleanly.  Single-spike
        # rheobase is much lower (~0.02 µA/cm²) — see the SUBTHRESHOLD_RESPONSE
        # comment — but resolving that floor would need finer steps.
        FI_CURVE: {
            "max_stimulus": 10.0,
            "stimulus_step": 1.0,
            "stimulus_duration": 100.0,
        },
        # Inherits the base HYPERPOLARIZATION_STEPS range (−10 → −2 µA/cm²).
        # Sustained hyperpolarization de-inactivates the TC-tuned ICaT
        # (g=2.5 mS/cm²); on release a textbook post-inhibitory LTS burst
        # fires (issue #287; McCormick & Huguenard 1992).  Ih (g=1.0 mS/cm²)
        # also contributes via sag and post-step overshoot.
        # Very low LTS rheobase (≈ 0.05 µA/cm² with slow-inactivating ICaT,
        # see SUBTHRESHOLD_RESPONSE) makes the global chirp default fire an
        # LTS even at amp=0.1, so a small hyperpolarizing hold is applied.
        # −1 µA/cm² parks the cell near −71 mV (further de-inactivating ICaT
        # without crossing the LTS threshold during the chirp swing); amp=0.25
        # then yields a ≈ 5 mV peak-to-peak subthreshold response over the
        # full chirp window.
        FREQUENCY_RESPONSE: {
            "dc_offset": -1.0,
            "amplitude": 0.25,
        },
    },
    tau_ca_ms=_TAU_CA_MS,
    protocols=(
        IV_CURVE,
        NA_CHANNEL_ACTIVATION,
        STEADY_STATE_INACTIVATION,
        FI_CURVE,
    ),
)


def make_thalamic_relay() -> Neuron:
    """Thalamocortical relay neuron (McCormick & Huguenard 1992).

    Single-compartment model (~20 µm soma with modest dendrites,
    area_cm2=12e-6 cm²; C ≈ 12 pF, R_n ≈ 80 MΩ).  The preset reproduces
    the post-inhibitory rebound LTS burst (3–7 Na⁺ spikes at 200–500 Hz on
    the LTS plateau) that defines TC burst mode (Sherman & Guillery 1996;
    Llinás & Jahnsen 1982).

    LTS burst mechanism:
        ICaT (``make_thalamic_relay_icat_channel``, g=2.5 mS/cm²) produces a
        low-threshold Ca²⁺ spike plateau when the ft gate is de-inactivated by
        prior hyperpolarization.  Ih (g=1.0 mS/cm²) activates during
        hyperpolarization and provides depolarizing drive on release, ensuring
        the membrane crosses the LTS threshold after a hyperpolarizing step.
        Without Ih, passive relaxation does not overshoot the LTS threshold.

    ICaT factory and slow inactivation:
        ``make_thalamic_relay_icat_channel`` uses a sigmoid-shaped ft
        inactivation time constant (tau_scale=100 ms) rather than the
        cosh-shaped Destexhe (1994) default.  McCormick & Huguenard (1992)
        report tau_h_T ≈ 25–40 ms in the depolarized range; the slower
        inactivation sustains the LTS plateau long enough to support the full
        multi-spike burst.

    Na/K kinetics and temperature:
        McCormick-Huguenard (1992) / Pospischil (2008) Traub-Miles Na⁺/K⁺
        kinetics (VT = −52 mV) replace the HH52 defaults.  MH92 channels were
        recorded at 36 °C; T_ref=309.15 K limits the runtime Q10 correction to
        ~1.12× (36→37 °C), preserving the published kinetics.  g_Na=45 mS/cm²
        and g_K=10 mS/cm² are explicit somatic densities for the
        single-compartment reduction; these land every M&H92 AP-shape metric
        (peak, AHP, half-width, threshold, firing rate) inside its acceptance
        band while preserving the LTS burst phenotype.

    Passive properties:
        Pure K⁺ background leak (g_KL=0.19 mS/cm², no Na-leak channel) gives
        τ_m ≈ 5.26 ms and R_in ≈ 5.26 kΩ·cm².  The MH92 K⁺ kinetics produce
        negligible window current at rest (n_inf ≈ 0.004), so the leak must
        be pure-K⁺ to balance the ICaT and Ih window inward currents.

    Coupled equilibrium:
        v_rest and ca_init are the coupled (V, ca_i) equilibrium at rest:
        the ICaT window current elevates ca_i above ca_rest even at v_rest.
        If g_CaT, g_Ih, or the ICaT factory are ever retuned, re-run
        ``find_resting_equilibrium`` to recompute v_rest, g_KL, and ca_init.

    References:
        - McCormick & Huguenard (1992), J. Neurophysiol. 68:1384 (TC Na/K/ICaT)
        - Pospischil et al. (2008), Biol. Cybern. 99:427, Table 2 (TC params)
        - Sherman & Guillery (1996), J. Neurophysiol. 76:1367 (TC burst mode)
        - Llinás & Jahnsen (1982), Nature 297:406 (LTS in TC neurons)

    Returns:
        Fully-configured :class:`~neuroclamp.Neuron` — ~20 µm soma
        (area_cm2=12e-6 cm²) with MH92/Pospischil Na/K core, TC-tuned ICaT,
        Ih, and tuned CalciumDynamics.
    """
    return Neuron(
        v_rest=-69.2550,
        T_ref=309.15,
        channels=(
            make_thalamic_relay_na_channel(g_max=45.0),
            make_thalamic_relay_k_channel(g_max=10.0),
            # K-leak only — pure-K⁺ background.
            make_k_leak_channel(g_max=0.19),
            make_thalamic_relay_icat_channel(g_max=2.5),
            make_ih_channel(g_max=1.0),
        ),
        # ca_init is the coupled (V, ca_i) equilibrium at v_rest — ICaT window
        # current at rest elevates ca_i above ca_rest.  Use
        # find_resting_equilibrium to recompute if CalciumDynamics or channel
        # parameters change.
        calcium_dynamics=CalciumDynamics(
            alpha_ca=2.6e-5, tau_ca=_TAU_CA_MS, ca_rest=1e-4, ca_init=6.9107e-4
        ),
        area_cm2=12e-6,
    )
