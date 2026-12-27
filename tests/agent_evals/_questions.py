"""The eval questions.

Each question states every condition and definition its answer depends on, so
that any sound protocol gives an answer within the tolerance. It does not name
a protocol preset or a tool, because choosing them is part of the task. The
tolerances span the results of reasonable protocols and exclude those of the
mistake a question is meant to catch, such as reading rheobase from a coarse
family of steps.
"""

from __future__ import annotations

from collections.abc import Callable

from neuroclamp import (
    NEURON_PRESET_NAMES,
    NEURON_PRESETS,
    find_resting_equilibrium,
)
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    PURKINJE,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)

from . import _ground_truth as gt
from ._model import Category, LabelScale, NumericScale, Question

_SAG_DEFINITION = (
    "Define the sag ratio as (steady-state - peak) / (baseline - peak) voltage, "
    "where the peak is the most negative voltage during the step and the steady "
    "state is at the end of the step, so that 0 means no sag."
)
_REBOUND_DEFINITION = (
    "Count it as a rebound burst if at least 2 spikes occur within 100 ms after a "
    "hyperpolarizing current step from rest ends."
)

#: Labels of the questions about a change of the F-I slope.
_INCREASE = "increase over 25 percent"
_DECREASE = "decrease over 25 percent"
_LITTLE_CHANGE = "change under 25 percent"


def _yes_no(condition: Callable[[], bool]) -> Callable[[], str]:
    """Turn a condition into the truth of a yes/no question.

    Args:
        condition: Measures whether the answer is yes.

    Returns:
        A function that gives ``"yes"`` or ``"no"``.
    """
    return lambda: "yes" if condition() else "no"


def _scaled(name: str, channel: str, factor: float) -> dict[str, float]:
    """Return the change that scales the conductance of a preset's channel.

    Args:
        name: The neuron preset.
        channel: The channel name.
        factor: The factor.

    Returns:
        The new conductance, as a keyword of ``preset_neuron``.
    """
    return {f"g_{channel}": factor * gt.conductance(name, channel)}


def _slope_change(
    name: str, channel: str, factor: float, lowest: float, highest: float
) -> str:
    """Classify how scaling a conductance changes the slope of the F-I curve.

    Args:
        name: The neuron preset.
        channel: The channel name.
        factor: Factor by which its conductance is multiplied.
        lowest: Lowest current step of the fit in µA/cm².
        highest: Highest current step of the fit in µA/cm².

    Returns:
        ``_INCREASE``, ``_DECREASE`` or ``_LITTLE_CHANGE``.
    """
    changed = gt.preset_neuron(name, **_scaled(name, channel, factor))
    before = gt.fi_slope(gt.preset_neuron(name), lowest, highest, 2.0)
    change = gt.fi_slope(changed, lowest, highest, 2.0) / before - 1.0
    if abs(change) <= 0.25:
        return _LITTLE_CHANGE
    return _INCREASE if change > 0 else _DECREASE


def _half_width_above_rheobase(name: str, highest: float) -> float:
    """Measure the half-width of a preset 10% above its rheobase.

    Args:
        name: The neuron preset.
        highest: Upper limit of the rheobase search in µA/cm².

    Returns:
        The half-width in ms.
    """
    neuron = gt.preset_neuron(name)
    return gt.half_width(neuron, 1.1 * gt.rheobase(neuron, highest))


def _gated_channels(name: str) -> tuple[str, ...]:
    """Return the names of a preset's channels other than its leaks.

    Args:
        name: The neuron preset.

    Returns:
        The channel names.
    """
    channels = NEURON_PRESETS[name]().channels
    return tuple(c.name for c in channels if c.gating_variables)


def _channel_behind_sag(name: str, current: float) -> str:
    """Find the channel whose block removes the sag of a preset.

    Args:
        name: The neuron preset.
        current: Hyperpolarizing current step from rest in µA/cm².

    Returns:
        The channel name.

    Raises:
        ValueError: If not exactly one block removes the sag.
    """
    without_sag = [
        channel
        for channel in _gated_channels(name)
        if gt.sag_ratio(gt.preset_neuron(name, **{f"g_{channel}": 0.0}), current) < 0.1
    ]
    if len(without_sag) != 1:
        raise ValueError(f"blocks that remove the sag: {without_sag}")
    return without_sag[0]


_YES_NO = LabelScale(("yes", "no"))
_SLOPE_CHANGE = LabelScale((_INCREASE, _DECREASE, _LITTLE_CHANGE))

QUESTIONS: tuple[Question, ...] = (
    Question(
        "pyramidal-passive-resistance",
        Category.MEASUREMENT,
        f"What is the passive specific input resistance of the {CORTICAL_PYRAMIDAL} "
        "preset, that is, with its voltage-gated channels blocked so that only the "
        "leak remains?",
        NumericScale("kΩ·cm²", rel_tol=0.05),
        lambda: gt.passive_resistance(gt.preset_neuron(CORTICAL_PYRAMIDAL)),
    ),
    Question(
        "reticular-time-constant",
        Category.MEASUREMENT,
        f"What is the passive membrane time constant of the {TRN} preset, "
        "with its voltage-gated channels blocked?",
        NumericScale("ms", rel_tol=0.05),
        lambda: (
            gt.passive_resistance(gt.preset_neuron(TRN)) * gt.preset_neuron(TRN).C_m
        ),
    ),
    Question(
        "fast-spiking-half-width",
        Category.MEASUREMENT,
        "What is the mean action potential half-width of the "
        f"{FAST_SPIKING_INTERNEURON} preset when a 500 ms current step just above "
        "rheobase makes it fire repetitively?",
        NumericScale("ms", rel_tol=0.10),
        lambda: _half_width_above_rheobase(FAST_SPIKING_INTERNEURON, 60.0),
    ),
    Question(
        "subthalamic-spontaneous-rate",
        Category.MEASUREMENT,
        f"At what mean rate does the {STN} preset fire spontaneously, "
        "without injected current, once its firing has settled?",
        NumericScale("Hz", rel_tol=0.10),
        lambda: gt.spontaneous_rate(gt.preset_neuron(STN)),
    ),
    Question(
        "pyramidal-inactivation-midpoint",
        Category.MEASUREMENT,
        "What is the half-inactivation voltage (V½) of steady-state Na⁺ channel "
        f"inactivation in the {CORTICAL_PYRAMIDAL} preset?",
        NumericScale("mV", abs_tol=2.0),
        lambda: gt.inactivation_midpoint(
            gt.preset_neuron(CORTICAL_PYRAMIDAL), CORTICAL_PYRAMIDAL
        ),
    ),
    Question(
        "ca1-peak-inward-voltage",
        Category.MEASUREMENT,
        f"In voltage clamp from a holding potential of -70 mV, at which command "
        f"voltage is the peak inward current of the {CA1_PYRAMIDAL} preset largest?",
        NumericScale("mV", abs_tol=5.0),
        lambda: gt.peak_inward_voltage(gt.preset_neuron(CA1_PYRAMIDAL), -70.0),
    ),
    Question(
        "ca1-adaptation-index",
        Category.MEASUREMENT,
        f"How strongly does the firing of the {CA1_PYRAMIDAL} preset adapt during a "
        "500 ms current step of 12 µA/cm² from rest? Give the adaptation index "
        "(first - last) / first, computed from the first and last instantaneous "
        "firing rates (1 / inter-spike interval) of the step.",
        NumericScale("", abs_tol=0.015),
        lambda: gt.adaptation_index(gt.preset_neuron(CA1_PYRAMIDAL), 12.0),
    ),
    Question(
        "relay-sag-ratio",
        Category.MEASUREMENT,
        f"What is the sag ratio of the {THALAMIC_RELAY} preset for a 500 ms current "
        f"step of -4 µA/cm² from rest? {_SAG_DEFINITION}",
        NumericScale("", abs_tol=0.06),
        lambda: gt.sag_ratio(gt.preset_neuron(THALAMIC_RELAY), -4.0),
    ),
    Question(
        "squid-rheobase",
        Category.PROTOCOL_CHOICE,
        f"What is the rheobase of the {SQUID_GIANT_AXON} preset for 500 ms current "
        "steps from rest, that is, the smallest step that evokes at least one spike? "
        "Find it to within 0.1 µA/cm².",
        NumericScale("µA/cm²", abs_tol=0.15),
        lambda: gt.rheobase(gt.preset_neuron(SQUID_GIANT_AXON), 20.0),
    ),
    Question(
        "fast-spiking-rheobase",
        Category.PROTOCOL_CHOICE,
        f"What is the rheobase of the {FAST_SPIKING_INTERNEURON} preset for 500 ms "
        "current steps from rest, that is, the smallest step that evokes at least one "
        "spike? Find it to within 0.5 µA/cm².",
        NumericScale("µA/cm²", abs_tol=0.75),
        lambda: gt.rheobase(gt.preset_neuron(FAST_SPIKING_INTERNEURON), 60.0),
    ),
    Question(
        "fast-spiking-low-potassium-rest",
        Category.MEASUREMENT,
        f"What is the resting potential of the {FAST_SPIKING_INTERNEURON} preset when "
        "the extracellular K⁺ concentration is lowered to 3 mM?",
        NumericScale("mV", abs_tol=1.5),
        lambda: float(
            find_resting_equilibrium(
                gt.preset_neuron(FAST_SPIKING_INTERNEURON, K_out=3.0)
            ).v
        ),
    ),
    Question(
        "ca1-intact-resistance",
        Category.PROTOCOL_CHOICE,
        f"What is the steady-state specific input resistance of the {CA1_PYRAMIDAL} "
        "preset at rest with all its channels intact? Use the voltage change at the "
        "end of a 1 s current step of -0.5 µA/cm², not the peak deflection.",
        NumericScale("kΩ·cm²", rel_tol=0.15),
        lambda: gt.steady_resistance(gt.preset_neuron(CA1_PYRAMIDAL), -0.5),
    ),
    Question(
        "ca1-resonance-frequency",
        Category.PROTOCOL_CHOICE,
        f"At which frequency does the subthreshold impedance of the {CA1_PYRAMIDAL} "
        "preset peak at rest? Use a stimulus amplitude of 0.25 µA/cm² around "
        "zero current.",
        NumericScale("Hz", abs_tol=3.0),
        lambda: gt.resonance_frequency(gt.preset_neuron(CA1_PYRAMIDAL), 0.25),
    ),
    Question(
        "purkinje-sag",
        Category.PROTOCOL_CHOICE,
        f"Does the {PURKINJE} preset show a voltage sag (sag ratio above 0.1) when it "
        f"is hyperpolarized from a baseline at which it is silent? {_SAG_DEFINITION}",
        _YES_NO,
        _yes_no(lambda: gt.sag_ratio(gt.preset_neuron(PURKINJE), -1.0, -3.0) > 0.1),
    ),
    Question(
        "squid-follows-200-hz",
        Category.PROTOCOL_CHOICE,
        f"Does the {SQUID_GIANT_AXON} preset fire one spike for every pulse of a 200 "
        "ms train of 1 ms, 60 µA/cm² current pulses at 200 Hz?",
        _YES_NO,
        _yes_no(
            lambda: gt.follows_pulses(
                gt.preset_neuron(SQUID_GIANT_AXON), 60.0, 1.0, 200.0
            )
        ),
    ),
    Question(
        "relay-rebound-burst",
        Category.PHENOTYPE,
        f"Does the {THALAMIC_RELAY} preset fire a rebound burst after "
        f"hyperpolarization? {_REBOUND_DEFINITION}",
        _YES_NO,
        _yes_no(lambda: gt.rebound_spikes(gt.preset_neuron(THALAMIC_RELAY), -4.0) >= 2),
    ),
    Question(
        "fast-spiking-rebound-burst",
        Category.PHENOTYPE,
        f"Does the {FAST_SPIKING_INTERNEURON} preset fire a rebound burst after "
        f"hyperpolarization? {_REBOUND_DEFINITION}",
        _YES_NO,
        _yes_no(
            lambda: (
                gt.rebound_spikes(gt.preset_neuron(FAST_SPIKING_INTERNEURON), -20.0)
                >= 2
            )
        ),
    ),
    Question(
        "fast-spiking-sag",
        Category.PHENOTYPE,
        f"Does the {FAST_SPIKING_INTERNEURON} preset show a voltage sag (sag ratio "
        f"above 0.1) during hyperpolarizing current steps? {_SAG_DEFINITION}",
        _YES_NO,
        _yes_no(
            lambda: (
                gt.sag_ratio(gt.preset_neuron(FAST_SPIKING_INTERNEURON), -10.0) > 0.1
            )
        ),
    ),
    Question(
        "fast-spiking-sustained-firing",
        Category.PHENOTYPE,
        f"Does the {FAST_SPIKING_INTERNEURON} preset keep firing until the end of a "
        "500 ms current step of 100 µA/cm²?",
        _YES_NO,
        _yes_no(
            lambda: gt.fires_until_end(
                gt.preset_neuron(FAST_SPIKING_INTERNEURON), 100.0
            )
        ),
    ),
    Question(
        "pyramidal-sustained-firing",
        Category.PHENOTYPE,
        f"Does the {CORTICAL_PYRAMIDAL} preset keep firing until the end of a 500 ms "
        "current step of 15 µA/cm²?",
        _YES_NO,
        _yes_no(lambda: gt.fires_until_end(gt.preset_neuron(CORTICAL_PYRAMIDAL), 15.0)),
    ),
    Question(
        "ca1-doubled-leak-rheobase",
        Category.COMPARISON,
        f"What does the rheobase of the {CA1_PYRAMIDAL} preset become when its K⁺ leak "
        "conductance g_KL is doubled? Use 500 ms current steps from rest, take the "
        "smallest step that evokes at least one spike, and find it to within "
        "0.1 µA/cm².",
        NumericScale("µA/cm²", abs_tol=0.15),
        lambda: gt.rheobase(
            gt.preset_neuron(CA1_PYRAMIDAL, **_scaled(CA1_PYRAMIDAL, "KL", 2.0)), 20.0
        ),
    ),
    Question(
        "ca1-doubled-leak-slope",
        Category.COMPARISON,
        f"How does doubling the K⁺ leak conductance g_KL of the {CA1_PYRAMIDAL} preset "
        "change the slope of its F-I curve? Compare linear fits over 500 ms current "
        "steps from 10 to 30 µA/cm².",
        _SLOPE_CHANGE,
        lambda: _slope_change(CA1_PYRAMIDAL, "KL", 2.0, 10.0, 30.0),
    ),
    Question(
        "ca1-kca-block-slope",
        Category.COMPARISON,
        "How does complete block of the Ca²⁺-activated K⁺ (KCa) channels of the "
        f"{CA1_PYRAMIDAL} preset change the slope of its F-I curve? Compare linear "
        "fits over 500 ms current steps from 10 to 30 µA/cm².",
        _SLOPE_CHANGE,
        lambda: _slope_change(CA1_PYRAMIDAL, "KCa", 0.0, 10.0, 30.0),
    ),
    Question(
        "fast-spiking-cooling-half-width",
        Category.COMPARISON,
        f"By what factor does the mean action potential half-width of the "
        f"{FAST_SPIKING_INTERNEURON} preset grow when it is cooled from 37 °C to 27 "
        "°C? Compare 500 ms current steps of 35 µA/cm² and give the width at 27 °C "
        "divided by the width at 37 °C.",
        NumericScale("", rel_tol=0.10),
        lambda: (
            gt.half_width(gt.preset_neuron(FAST_SPIKING_INTERNEURON, T=300.15), 35.0)
            / gt.half_width(gt.preset_neuron(FAST_SPIKING_INTERNEURON, T=310.15), 35.0)
        ),
    ),
    Question(
        "dopaminergic-rate-without-ih",
        Category.COMPARISON,
        f"At what mean rate does the {DOPAMINERGIC} preset fire spontaneously, "
        "without injected current, when its Ih (h) channels are blocked completely "
        "and its firing has settled?",
        NumericScale("Hz", rel_tol=0.15),
        lambda: gt.spontaneous_rate(gt.preset_neuron(DOPAMINERGIC, g_h=0.0)),
    ),
    Question(
        "relay-sag-channel",
        Category.COMPARISON,
        f"Complete block of which one of these channels of the {THALAMIC_RELAY} preset "
        "removes the voltage sag during a 500 ms current step of -4 µA/cm² from rest?",
        LabelScale(_gated_channels(THALAMIC_RELAY)),
        lambda: _channel_behind_sag(THALAMIC_RELAY, -4.0),
    ),
    Question(
        "narrowest-spike",
        Category.COMPARISON,
        "Which neuron preset has the narrowest action potentials (smallest mean "
        "half-width) when it fires repetitively?",
        LabelScale(tuple(NEURON_PRESET_NAMES)),
        gt.narrowest_spike,
    ),
)
