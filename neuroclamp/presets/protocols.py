"""Protocol presets and the dispatcher that builds protocol arrays.

Holds the base :data:`PROTOCOL_PRESETS` dict (clamp/timing/stimulus
parameters, keyed by protocol-preset name) and
:func:`build_protocol_from_preset`, which composes a preset with any
neuron-specific adjustments and forwards the result to the appropriate
builder.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from neuroclamp.channels import IonChannel, IonSpecies, NernstSpec
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CURRENT_CLAMP,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    INACTIVATION_PROTOCOL,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    REPETITIVE_FIRING,
    STEADY_STATE_INACTIVATION,
    SUBTHRESHOLD_RESPONSE,
    VOLTAGE_CLAMP,
)
from neuroclamp.neuron import Neuron

if TYPE_CHECKING:
    from neuroclamp.protocols import ClampProtocol

PROTOCOL_PRESETS: dict[str, dict[str, Any]] = {
    ACTION_POTENTIAL: {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 10.0,
        "stimulus_duration": 30.0,
        "post_stimulus_duration": 10.0,
        "min_stimulus": 10.0,
        "max_stimulus": 10.0,
        "stimulus_step": 0.0,
    },
    SUBTHRESHOLD_RESPONSE: {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 10.0,
        "stimulus_duration": 30.0,
        "post_stimulus_duration": 10.0,
        "min_stimulus": 1.5,
        "max_stimulus": 1.5,
        "stimulus_step": 0.0,
    },
    REPETITIVE_FIRING: {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 10.0,
        "stimulus_duration": 180.0,
        "post_stimulus_duration": 10.0,
        "min_stimulus": 15.0,
        "max_stimulus": 15.0,
        "stimulus_step": 0.0,
    },
    FI_CURVE: {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 10.0,
        "stimulus_duration": 50.0,
        "post_stimulus_duration": 10.0,
        "min_stimulus": 0.0,
        "max_stimulus": 20.0,
        "stimulus_step": 2.5,
    },
    HYPERPOLARIZATION_STEPS: {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 50.0,
        "stimulus_duration": 300.0,
        "post_stimulus_duration": 100.0,
        "min_stimulus": -10.0,
        "max_stimulus": -2.0,
        "stimulus_step": 2.0,
    },
    IV_CURVE: {
        "clamp_mode": VOLTAGE_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 5.0,
        "stimulus_duration": 20.0,
        "post_stimulus_duration": 5.0,
        "min_stimulus": -100.0,
        "max_stimulus": 60.0,
        "stimulus_step": 10.0,
        "holding_voltage": -70.0,
    },
    NA_CHANNEL_ACTIVATION: {
        "clamp_mode": VOLTAGE_CLAMP,
        "protocol_type": "Step",
        "pre_stimulus_duration": 5.0,
        "stimulus_duration": 20.0,
        "post_stimulus_duration": 5.0,
        "holding_voltage": -70.0,
        "min_stimulus": -60.0,
        "max_stimulus": 60.0,
        "stimulus_step": 10.0,
    },
    # Two-pulse steady-state inactivation: a long conditioning prepulse (150 ms,
    # ample for the Na+ h gate to reach steady state) at each voltage from -120
    # to -20 mV in 10 mV steps, then a brief fixed test pulse to 0 mV (well past
    # Na+ activation V½, near peak open probability) whose peak inward current
    # measures the available (non-inactivated) channel fraction.  The post-test
    # tail (30 ms) is generous so the test-pulse transient sits away from the
    # right edge of the trace rather than crammed against it.
    STEADY_STATE_INACTIVATION: {
        "clamp_mode": VOLTAGE_CLAMP,
        "protocol_type": INACTIVATION_PROTOCOL,
        "pre_stimulus_duration": 150.0,
        "stimulus_duration": 15.0,
        "post_stimulus_duration": 30.0,
        "min_stimulus": -120.0,
        "max_stimulus": -20.0,
        "stimulus_step": 10.0,
        "test_pulse_voltage": 0.0,
    },
    # Tuned so the chirp response stays subthreshold for the quiescent-at-rest
    # presets (Squid, FSI, Cortical Pyramidal, CA1) and produces a clean
    # impedance profile without any user tweaking — amp=0.25 µA/cm² gives a
    # few-mV peak-to-peak swing, small enough for the linear regime and large
    # enough for usable SNR; 1000 ms is long enough to resolve the few-Hz Ih
    # resonance band.  Autonomous pacemakers (Purkinje, SNc DA, STN, TRN) and
    # the burst-mode Thalamic Relay still need a hyperpolarizing holding
    # current; their per-neuron PROTOCOL_ADJUSTMENTS[FREQUENCY_RESPONSE]
    # overrides supply it.
    FREQUENCY_RESPONSE: {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Chirp",
        "pre_stimulus_duration": 0.0,
        "stimulus_duration": 1000.0,
        "post_stimulus_duration": 0.0,
        "dc_offset": 0.0,
        "amplitude": 0.25,
        "start_frequency": 1.0,
        "end_frequency": 100.0,
    },
}

PROTOCOL_PRESET_NAMES: list[str] = list(PROTOCOL_PRESETS.keys())

#: What each protocol preset measures, in one line, keyed by preset name.
PROTOCOL_PRESET_DESCRIPTIONS: dict[str, str] = {
    ACTION_POTENTIAL: "One current step that fires an action potential.",
    SUBTHRESHOLD_RESPONSE: "One small current step for the passive response.",
    REPETITIVE_FIRING: "One long current step to observe firing and adaptation.",
    FI_CURVE: "A family of current steps for firing rate against current.",
    HYPERPOLARIZATION_STEPS: "Negative current steps to reveal sag and rebound.",
    IV_CURVE: "A family of voltage steps for current against voltage.",
    NA_CHANNEL_ACTIVATION: "Voltage steps with every non-Na⁺ channel blocked.",
    STEADY_STATE_INACTIVATION: "Conditioning prepulses then a fixed test pulse.",
    FREQUENCY_RESPONSE: "A chirp current for impedance and resonance.",
}


def carries_sodium(channel: IonChannel) -> bool:
    """Return whether *channel* carries Na⁺ through a Nernst reversal.

    Args:
        channel: An ion channel.

    Returns:
        ``True`` if the channel's reversal is the Na⁺ Nernst potential.
        Mixed-cation channels such as Ih, which use the Goldman equation,
        return ``False`` although they pass some Na⁺.
    """
    spec = channel.reversal_spec
    return isinstance(spec, NernstSpec) and spec.species is IonSpecies.SODIUM


def _non_sodium_channels(neuron: Neuron) -> tuple[str, ...]:
    """Name the channels of *neuron* that do not carry Na⁺.

    Args:
        neuron: The neuron whose channels are examined.

    Returns:
        Channel names, in the neuron's channel order.
    """
    return tuple(ch.name for ch in neuron.channels if not carries_sodium(ch))


#: Channels a protocol preset blocks, keyed by protocol-preset name.  Each
#: value takes the neuron and returns the names of the channels to set to zero
#: conductance, so the block follows whichever channels the cell has.  Na+
#: channel activation leaves only the Na⁺ currents, as a TEA/4-AP/Cd²⁺/Cs⁺
#: cocktail does in a voltage-clamp experiment.
PROTOCOL_CHANNEL_BLOCKS: dict[str, Callable[[Neuron], tuple[str, ...]]] = {
    NA_CHANNEL_ACTIVATION: _non_sodium_channels,
}


def resolve_protocol_preset(
    preset_name: str,
    neuron_preset: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Merge a protocol preset with a neuron's adjustments and overrides.

    Starts from :data:`PROTOCOL_PRESETS`, applies any neuron-specific
    adjustments from :data:`NEURON_PROTOCOL_ADJUSTMENTS` when *neuron_preset*
    is supplied, then applies the *overrides*.

    Args:
        preset_name: Key in :data:`PROTOCOL_PRESETS`.
        neuron_preset: Optional key in :data:`NEURON_PRESETS`.
        **overrides: Values that replace any preset or neuron-adjustment value.

    Returns:
        A new dict holding ``clamp_mode``, ``protocol_type`` and the builder
        parameters that the preset sets.

    Raises:
        KeyError: If *preset_name* is not in :data:`PROTOCOL_PRESETS`.
    """
    # Deferred import: NEURON_PROTOCOL_ADJUSTMENTS lives in the parent package,
    # which itself re-exports this function.
    from neuroclamp.presets import NEURON_PROTOCOL_ADJUSTMENTS

    if preset_name not in PROTOCOL_PRESETS:
        raise KeyError(
            f"Unknown protocol preset {preset_name!r}. "
            f"Available: {list(PROTOCOL_PRESETS)}"
        )

    config: dict[str, Any] = dict(PROTOCOL_PRESETS[preset_name])
    if neuron_preset is not None:
        neuron_adjustments = NEURON_PROTOCOL_ADJUSTMENTS.get(neuron_preset, {})
        config.update(neuron_adjustments.get(preset_name, {}))
    config.update(overrides)
    return config


def build_protocol_from_preset(
    preset_name: str,
    neuron_preset: str | None = None,
    sampling_frequency: float = 40_000.0,
    **overrides: Any,
) -> "ClampProtocol":
    """Build a protocol from a named preset.

    Resolves the parameters with :func:`resolve_protocol_preset`, then
    dispatches to :func:`build_current_protocol` or
    :func:`build_voltage_protocol`.

    Args:
        preset_name: Key in :data:`PROTOCOL_PRESETS`.
        neuron_preset: Optional key in :data:`NEURON_PRESETS`.  When given,
            neuron-specific parameter adjustments are merged on top of the base
            preset before *overrides* are applied.
        sampling_frequency: Sampling frequency in Hz.  Defaults to the
            standard simulation rate (40 kHz).
        **overrides: Additional keyword arguments that override any preset or
            neuron-adjustment values.  Use builder parameter names
            (e.g. ``min_stimulus``, ``stimulus_step``).

    Returns:
        The protocol, whose ``stimulus`` has shape ``(n_sweeps, n_samples)``.

    Raises:
        KeyError: If *preset_name* is not in :data:`PROTOCOL_PRESETS`.
        ValueError: If the resolved parameters are invalid for the chosen
            protocol type.
    """
    # Deferred import avoids a circular dependency at module load time:
    # neuroclamp.protocols.builders pulls in heavy numerical code.
    from neuroclamp.protocols.builders import (
        build_current_protocol,
        build_voltage_protocol,
    )

    config = resolve_protocol_preset(preset_name, neuron_preset, **overrides)

    clamp_mode: str = config.pop("clamp_mode", "Current Clamp")
    protocol_type: str = config.pop("protocol_type", "Step")

    if clamp_mode == "Current Clamp":
        return build_current_protocol(
            protocol_type=protocol_type,
            sampling_frequency=sampling_frequency,
            **config,
        )
    return build_voltage_protocol(
        protocol_type=protocol_type,
        sampling_frequency=sampling_frequency,
        **config,
    )
