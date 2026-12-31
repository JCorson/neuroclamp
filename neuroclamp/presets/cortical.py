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
    # 0.5 µA/cm² peaks near −65 mV, well below the spike threshold.
    SUBTHRESHOLD_RESPONSE: {
        "min_stimulus": 0.5,
        "max_stimulus": 0.5,
    },
    # 2.5 µA/cm² evokes one AP about 13 ms into the step.  Steps of 13–25 ms
    # evoke exactly one AP during the step; 30 ms evokes a second.
    ACTION_POTENTIAL: {
        "min_stimulus": 2.5,
        "max_stimulus": 2.5,
        "stimulus_duration": 15.0,
    },
    # 800 ms at 5 µA/cm² is long enough for IM to accumulate and lengthen the
    # inter-spike intervals (spike-frequency adaptation), from about 12 ms at
    # the start of the train to 16 ms at its end.
    REPETITIVE_FIRING: {
        "min_stimulus": 5.0,
        "max_stimulus": 5.0,
        "stimulus_duration": 800.0,
        "pre_stimulus_duration": 50.0,
        "post_stimulus_duration": 50.0,
    },
    # The rheobase is about 0.35 µA/cm², so every step above 0 fires: about 20 Hz
    # at 1.5 µA/cm² and 110 Hz at 10.5 µA/cm².  12 µA/cm² causes depolarization
    # block after two spikes.  300 ms is long enough for IM-driven adaptation to
    # be visible within each sweep.
    FI_CURVE: {
        "max_stimulus": 12.0,
        "stimulus_step": 1.5,
        "stimulus_duration": 300.0,
    },
    # −5 → −1 µA/cm² gives peaks of −116 to −83 mV, with an Ih-driven sag of 16 to
    # 2 mV.  After the −5, −4 and −3 µA/cm² steps the cell fires one rebound
    # spike, about 43, 52 and 74 ms after release.  Ih that activated during the
    # step carries the membrane past rest, where INaP brings it to threshold;
    # without either current there is no rebound spike.  The cell has no ICaT, so
    # the rebound is not a low-threshold Ca²⁺ burst.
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
        Ih (g_h=0.07 mS/cm²) produces voltage sag; INaP (g_NaP=0.1 mS/cm²)
        provides a small persistent window current; IM (g_max=0.075 mS/cm²)
        drives spike-frequency adaptation.  At 31 °C the sag is 23% of the peak
        deflection at the end of a 500 ms step of 7.5 mV, against 20 ± 7% (SD)
        in layer 5 cells of mouse prefrontal cortex (Kroon et al. 2019).

    Passive properties:
        g_NaL + g_KL = 0.09 mS/cm² gives τ_m ≈ 11.1 ms and R_in ≈ 11.1 kΩ·cm²
        with every gated channel blocked.  Rest is −72.4 mV at 37 °C and
        −71.2 mV at 31 °C (−69.6 ± 3.2 mV (SD) in Kroon et al.).  The Na⁺ leak
        and Ih together hold it above E_K.  The split between g_NaL and g_KL is
        fitted to the recorded rest and sag, not taken from a measurement of the
        leak.  K_out=3.32 gives E_K ≈ −100 mV (Pospischil target).
        The area lumps soma and dendrites into one compartment.  170e-6 cm² is
        fitted to the input resistance in Kroon et al. (52.6 ± 22.2 MΩ (SD)): it
        gives 51 MΩ at 31 °C and 47 MΩ at 37 °C with every channel active.

    Zero-current points:
        The steady-state current is zero at three voltages in [−100, −20] mV:
        the stable rest at −72.4 mV and unstable points near −58.3 and
        −28.2 mV, where the Na⁺ window current outweighs the slow M-S Kv.
        ``find_resting_equilibrium`` picks the stable rest; which point
        ``find_zero_current_voltage`` returns depends on its search range.

    Known limitations:
        - The rheobase, 43 pA at 31 °C, is below the 184 ± 68 pA (SD) of
          Kroon et al., because INaP is large against the leak.  See
          https://github.com/JCorson/neuroclamp/issues/588.
        - Sag grows with the length of the step, to 34% after 1 s at 31 °C.
          Kroon et al. do not give the length of their steps, but average the
          last 200 ms of them.  Measured that way, sag at 31 °C is 21% for a
          500 ms step and 33% for a 1 s step.
        - The cell has no stable rest at K_out above about 4.2 mM at 37 °C, or
          3.95 mM at 31 °C.

    References:
        - Pospischil et al. (2008), Biol. Cybern. 99:427 (Traub-Miles Na)
        - Kroon et al. (2019), Sci. Rep. 9:5037 (rest, sag, spike shape)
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
        v_rest=-72.4,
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
            make_inap_channel(g_max=0.1),
            make_im_channel(g_max=0.075),
            make_mainen_sejnowski_kv_channel(g_max=1.8),
        ),
        area_cm2=170e-6,
    )
