"""Cortical RS pyramidal cell preset factory."""

from typing import Any

from neuroclamp.channels import (
    make_ih_channel,
    make_im_channel,
    make_inap_channel,
    make_k_leak_channel,
    make_mainen_sejnowski_kv_channel,
    make_na_leak_channel,
    make_nav12_channel,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
    REPETITIVE_FIRING,
    SUBTHRESHOLD_RESPONSE,
)
from neuroclamp.neuron import Neuron

PROTOCOL_ADJUSTMENTS: dict[str, dict[str, Any]] = {
    # 0.5 µA/cm² peaks near −68 mV, well below the spike threshold.
    SUBTHRESHOLD_RESPONSE: {
        "min_stimulus": 0.5,
        "max_stimulus": 0.5,
    },
    # 3 µA/cm² evokes one AP about 13 ms into the step.  Steps of 14–40 ms
    # evoke exactly one AP during the step; 45 ms evokes a second.
    ACTION_POTENTIAL: {
        "min_stimulus": 3.0,
        "max_stimulus": 3.0,
        "stimulus_duration": 15.0,
    },
    # 800 ms at 5 µA/cm² is long enough for IM to accumulate and lengthen the
    # inter-spike intervals (spike-frequency adaptation), from about 18 ms at
    # the start of the train to 22 ms at its end.
    REPETITIVE_FIRING: {
        "min_stimulus": 5.0,
        "max_stimulus": 5.0,
        "stimulus_duration": 800.0,
        "pre_stimulus_duration": 50.0,
        "post_stimulus_duration": 50.0,
    },
    # The rheobase is about 0.93 µA/cm², so every step above 0 fires, and to its
    # end: about 9 Hz at 1.5 µA/cm² and 100 Hz at 12 µA/cm².  Depolarization block
    # starts at about 15 µA/cm² for steps this long, above this range.  300 ms is
    # long enough for IM-driven adaptation to be visible within each sweep.
    FI_CURVE: {
        "max_stimulus": 12.0,
        "stimulus_step": 1.5,
        "stimulus_duration": 300.0,
    },
    # −5 → −1 µA/cm² gives peaks of −115 to −82 mV, with an Ih-driven sag of 15 to
    # 2 mV.  Ih that activated during the step carries the membrane past rest
    # after release, to −62 mV after the −5 µA/cm² step, without a rebound spike.
    HYPERPOLARIZATION_STEPS: {
        "min_stimulus": -5.0,
        "max_stimulus": -1.0,
        "stimulus_step": 1.0,
    },
}


def make_cortical_pyramidal() -> Neuron:
    """Cortical RS pyramidal cell (Pospischil 2008, Mainen-Sejnowski 1996).

    Single-compartment regular-spiking (RS) L5 pyramidal cell.  The preset
    reproduces the broad AP (half-width 1.0–2.5 ms), spike-frequency adaptation
    via IM, and voltage sag from Ih that are characteristic of RS cortical
    pyramidal cells.

    Na/K kinetics and temperature:
        Pospischil et al. (2008) Traub-Miles Na⁺ kinetics (VT = −56.2 mV,
        via ``make_nav12_channel``) provide the fast spike upstroke.
        Mainen & Sejnowski (1996) Kv kinetics (``make_mainen_sejnowski_kv_channel``)
        serve as the sole delayed rectifier; the HH-style core ``"K"`` channel
        is omitted from the preset's ``channels`` tuple entirely.
        The M-S Kv is essentially closed at rest
        (n_inf 50 % point near +4 mV) and deactivates on a τ ~1–2 ms scale —
        this slow-K balance is what broadens the AP into the 1.0–2.5 ms
        McCormick et al. (1985) half-width band.  A fast K (Pospischil n⁴)
        narrows the spike below 1 ms and is therefore excluded.
        Q10=1.0 with T_ref=307.15 K: Pospischil (2008) publish their kinetics
        at 34 °C without a Q10 correction; the M-S Kv rate constants are
        pre-scaled from 23→34 °C internally.  No further runtime scaling is
        applied.

    Slow Na inactivation and depolarization-block recovery:
        Two complementary slow gates ensure the cell repolarizes after
        sustained suprathreshold drive rather than hanging on a plateau:

        1. Fast-Na slow inactivation (sNa12, via ``make_nav12_channel``) —
           closes the residual fast-Na h-tail during prolonged depolarization.
           Fleidervish & Gutnick (1996) characterized this gate directly in
           cortical pyramidal cells; g_Na=70 mS/cm² compensates for the ~6 %
           rest-state availability reduction (sNa12_inf ≈ 0.94 at rest).
        2. INaP slow inactivation (sNaP, via ``make_inap_channel``) — removes
           the persistent Na⁺ window current that otherwise sustains the
           plateau (Magistretti & Alonso 1999).

        K_ATP is intentionally excluded: cortical pyramidal cells are not
        autonomous pacemakers, so the metabolic-safety K_ATP rescue is not
        biologically motivated.

    Additional subthreshold currents:
        Ih (g_h=0.07 mS/cm²) produces voltage sag; INaP (g_NaP=0.05 mS/cm²)
        provides a small persistent window current; IM (g_max=0.15 mS/cm²)
        drives spike-frequency adaptation.  At 31 °C the sag is 24% of the peak
        deflection at the end of a 500 ms step of 7.5 mV, against 20 ± 7% (SD)
        in layer 5 cells of mouse prefrontal cortex (Kroon et al. 2019).

        INaP and IM set the rheobase, and their conductances are chosen for it.
        At 31 °C it is 138 pA with 500 ms steps and about 190 pA with a 5 s ramp,
        the method of Kroon et al., who report 184 ± 68 pA (SD).  Both conductances
        are plausible for cortical cells, but neither is a layer 5 measurement:
        over the cell's area g_NaP is 8.5 nS, against 7.8 ± 1.1 nS (SEM) in CA1
        neurons (French et al. 1990), and g_M is within the 0.075–0.2 mS/cm²
        (mean 0.13) that Pospischil et al. fitted to excitatory regular-spiking
        cells of rat somatosensory cortex, with other IM kinetics.

    Rebound:
        After a hyperpolarizing step, Ih carries the membrane past rest (by 11 mV
        after 300 ms at −5 µA/cm²), but not to a spike at 37 °C unless the step
        is longer or stronger (see Known limitations).  Layer 5 cells of
        rat prefrontal cortex likewise show no large rebound depolarization
        unless their BK channels are kept from activating (Kurowski et al.
        2018).  The size of the overshoot is not fitted to recordings.

    Passive properties:
        g_NaL + g_KL = 0.09 mS/cm² gives τ_m ≈ 11.1 ms and R_in ≈ 11.1 kΩ·cm²
        with every gated channel blocked.  Rest is −73.2 mV at 37 °C and
        −72.2 mV at 31 °C (−69.6 ± 3.2 mV (SD) in Kroon et al.).  The Na⁺ leak
        and Ih together hold it above E_K.  The split between g_NaL and g_KL is
        fitted to the recorded rest and sag, not taken from a measurement of the
        leak.  K_out=3.32 gives E_K ≈ −100 mV (Pospischil target).
        The area lumps soma and dendrites into one compartment.  170e-6 cm²
        gives an input resistance of 43 MΩ at 31 °C and 41 MΩ at 37 °C with every
        channel active, within the 52.6 ± 22.2 MΩ (SD) of Kroon et al.

    Zero-current points:
        The steady-state current is zero at three voltages in [−100, −20] mV:
        the stable rest at −73.2 mV and unstable points near −44.1 and
        −29.6 mV, between which the Na⁺ window currents outweigh the K⁺ currents.
        ``find_resting_equilibrium`` picks the stable rest; which point
        ``find_zero_current_voltage`` returns depends on its search range.

    Known limitations:
        - Long or very strong hyperpolarizing steps still evoke a rebound spike:
          at 31 °C, 1 s at −5 µA/cm² does, and at 37 °C, 1 s at −7 µA/cm².
        - Sag grows with the length of the step, to 35% after 1 s at 31 °C.
          Kroon et al. do not give the length of their steps, but average the
          last 200 ms of them.  Measured that way, sag at 31 °C is 21% for a
          500 ms step and 33% for a 1 s step.
        - The cell has no stable rest at K_out above about 5.6 mM at 37 °C, or
          5.3 mM at 31 °C.

    References:
        - Pospischil et al. (2008), Biol. Cybern. 99:427 (Traub-Miles Na,
          range of g_M)
        - Kroon et al. (2019), Sci. Rep. 9:5037 (rest, sag, spike shape,
          rheobase)
        - French et al. (1990), J. Gen. Physiol. 95:1139 (INaP conductance, CA1)
        - Kurowski et al. (2018), Front. Cell. Neurosci. 12:93 (rebound in
          layer 5 prefrontal cells)
        - Mainen & Sejnowski (1996), Nature 382:363 (Kv kinetics)
        - McCormick et al. (1985), J. Neurophysiol. 54:782 (RS AP-shape bands)
        - Fleidervish & Gutnick (1996), J. Physiol. 493:83 (slow Na inactivation
          in cortical pyramidal cells — primary source)
        - Magistretti & Alonso (1999), J. Gen. Physiol. 114:491 (INaP slow
          inactivation)
        - Mickus, Jung & Spruston (1999), Biophys. J. 76:846 (slow Na
          inactivation, CA1 pyramidal — same Na-channel family)

    Returns:
        Fully-configured :class:`~neuroclamp.Neuron` — soma and dendrites
        lumped into one compartment (area_cm2=170e-6 cm²) with Nav1.2/M-S Kv
        core, slow Na inactivation, Ih/INaP/IM auxiliary channels, and Na⁺ and
        K⁺ leaks.
    """
    return Neuron(
        # Zero-current potential at 37 °C.
        v_rest=-73.2,
        K_out=3.32,
        Q10=1.0,
        T_ref=307.15,
        channels=(
            make_nav12_channel(g_max=70.0),
            # No HH-style core K — Mainen-Sejnowski Kv is the sole delayed
            # rectifier (added below).  See preset docstring.
            make_na_leak_channel(g_max=0.013),
            make_k_leak_channel(g_max=0.077),
            make_ih_channel(g_max=0.07),
            make_inap_channel(g_max=0.05),
            make_im_channel(g_max=0.15),
            make_mainen_sejnowski_kv_channel(g_max=1.8),
        ),
        area_cm2=170e-6,
    )
