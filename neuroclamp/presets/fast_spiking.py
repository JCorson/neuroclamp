"""Cortical fast-spiking interneuron preset factory."""

from typing import Any

from neuroclamp.channels import (
    make_ikv31_channel,
    make_k_leak_channel,
    make_na_leak_channel,
    make_nav11_channel,
    make_pospischil_k_channel,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
)
from neuroclamp.neuron import Neuron

PROTOCOL_ADJUSTMENTS: dict[str, dict[str, Any]] = {
    # 15 µA/cm² is about 1.5× the rheobase (10 µA/cm²).  Steps of 3–6 ms evoke
    # exactly one AP; 7 ms evokes a second.
    ACTION_POTENTIAL: {
        "min_stimulus": 15.0,
        "max_stimulus": 15.0,
        "stimulus_duration": 5.0,
    },
    # The steps from 15 µA/cm² fire at about 220 to 440 Hz, within the
    # 100-500 Hz range of recorded FS interneurons.
    FI_CURVE: {
        "max_stimulus": 40.0,
        "stimulus_step": 5.0,
    },
    # R_in is about 5.7 kΩ·cm², so −4 → −1 µA/cm² gives peaks of −96 to
    # −79 mV.  Without Ih or ICaT the cell shows no sag and no rebound spikes.
    HYPERPOLARIZATION_STEPS: {
        "min_stimulus": -4.0,
        "max_stimulus": -1.0,
        "stimulus_step": 1.0,
    },
}


def make_fast_spiking_interneuron() -> Neuron:
    """Cortical fast-spiking interneuron (Erisir 1999, Pospischil 2008).

    Single-compartment model of a cortical FS basket/chandelier interneuron.
    The preset reproduces non-adapting high-frequency firing (100–500 Hz) with
    a narrow AP (half-width ≈ 0.26 ms at 37 °C and 0.45 ms at 31 °C).

    Na/K kinetics:
        Pospischil et al. (2008) Traub-Miles kinetics, characterized at 34 °C.
        T_ref=307.15 K limits the runtime Q10 correction at 37 °C to ~1.4×.
        Kinetics characterized at room temperature would need a ~5.2×
        correction, which over-accelerates Na⁺ inactivation and causes
        depolarization block after the first AP.

    Slow Na inactivation (Nav1.1 isoform):
        ``make_nav11_channel`` adds a Nav1.1-flavoured slow inactivation gate
        (V½ = −45 mV, τ_floor = 5000 ms).  Nav1.1 is the dominant Na⁺ channel
        isoform in FS interneurons; the slow gate is too slow to accumulate
        significantly at FSI firing rates, so it does not cause adaptation.

    IKv3.1 delayed rectifier:
        Kv3.1-type K⁺ channel (V₁/₂ = −12.4 mV, fast deactivation) carries
        about half of the K⁺ charge that repolarizes the AP, and the
        Pospischil delayed rectifier carries the rest.  It keeps the AP
        narrow: without it the half-width is about 20% larger.  In recorded
        cells, blocking Kv3 channels also impairs high-frequency firing
        (Erisir et al. 1999); this model still fires fast without Kv3.1,
        because the Pospischil rectifier alone repolarizes it.

    Passive properties:
        g_NaL + g_KL = 0.175 mS/cm² gives τ_m ≈ 5.7 ms, and the split between
        them puts rest near −73 mV at 37 °C and −72 mV at 31 °C.  The area
        lumps soma and dendrites into one compartment: the τ_m and input
        resistance recorded by Goldberg et al. (2008) imply C ≈ 70 pF, or
        70e-6 cm² at 1 µF/cm².  R_in ≈ 78 MΩ (82 MΩ from the leak alone).

    AP shape and firing at 15 µA/cm² and 37 °C:
        - AP peak: ~+35 mV  (band +10 to +40 mV)
        - Half-width: ~0.26 ms  (band 0.20–0.48 ms, Goldberg et al. 2008)
        - Firing rate: ~220 Hz  (band 100–500 Hz)
        - AHP depth: ~−81 mV  (deeper than recorded, see below)

    Known limitation:
        The AHP is too deep: its trough is about 40 mV below the spike
        threshold, against 18.7 ± 8.7 mV (SD) in Goldberg et al. (2008).  K⁺
        conductance strong enough to keep the AP narrow pulls the membrane
        close to E_K, and the leak is too small to oppose it.  The
        single-compartment FS model of Golomb et al. (2007) has the same
        error; they suggest that filtering between a distant spike initiation
        site and the soma contributes to the shallower recorded AHP.  One
        compartment cannot show this.  An axon initial segment is tracked in
        https://github.com/JCorson/neuroclamp/issues/50.

    References:
        - Erisir et al. (1999), J. Neurophysiol. 82:2476 (Kv3.1 kinetics)
        - Goldberg et al. (2008), Neuron 58:387 (passive properties, half-width, AHP)
        - Golomb et al. (2007), PLoS Comput. Biol. 3:e156 (FS model, AHP)
        - Pospischil et al. (2008), Biol. Cybern. 99:427 (Traub-Miles Na/K)
        - Kawaguchi (1995), J. Neurosci. 15:2638 (FS phenotype)
        - Wang & Buzsáki (1996), J. Neurosci. 16:6402 (IKv3.1 role)
        - Patel et al. (2015), PLOS ONE 10:e0133485 (Nav1.1 slow inactivation)

    Returns:
        Fully-configured :class:`~neuroclamp.Neuron` — soma and dendrites
        lumped into one compartment (area_cm2=70e-6 cm²) with Pospischil Na/K
        core, Nav1.1 slow inactivation and IKv3.1 auxiliary channel.
    """
    return Neuron(
        # Zero-current potential at 37 °C.
        v_rest=-73.0,
        T_ref=307.15,
        channels=(
            make_nav11_channel(g_max=50.0),
            make_pospischil_k_channel(g_max=30.0),
            make_na_leak_channel(g_max=0.027),
            make_k_leak_channel(g_max=0.148),
            make_ikv31_channel(g_max=80.0),
        ),
        area_cm2=70e-6,
    )
