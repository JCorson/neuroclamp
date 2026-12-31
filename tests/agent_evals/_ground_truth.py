"""Measurements that give the eval questions their true answers.

The evals test the agent, not ``neuroclamp``. The true answer is what the
simulator gives when a neuron is measured properly, so the truth and the agent's
answer come from the same simulator, and the evals cannot detect an error in it.

The functions never use ``neuroclamp_agent``, so a fault in the agent's tools
cannot also be in the truth. They differ in how much they share with the library
analyses that the tools wrap:

- ``passive_resistance`` follows from the leak conductances, without simulation.
- ``rheobase``, ``spontaneous_rate``, ``steady_resistance``, ``follows_pulses``
  and ``resonance_frequency`` use their own protocol and calculation.
- ``sag_ratio``, ``rebound_spikes``, ``adaptation_index``, ``fires_until_end``
  and ``peak_inward_voltage`` compute what a library analysis also computes, but
  from the simulated traces. An error in that analysis makes the agent's answer
  differ from the truth.
- ``half_width``, ``narrowest_spike``, ``fi_slope`` and ``inactivation_midpoint``
  call the library analysis. An error in it affects the truth and the agent's
  answer alike, so the evals cannot detect it.

Current-clamp runs start from the neuron's resting state under the holding
current, as the agent's runs do. A measurement that is not defined for a neuron
raises ``ValueError``, so that a preset change cannot turn it into a misleading
truth.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from neuroclamp import (
    NEURON_PRESETS,
    ClampRun,
    Neuron,
    analyze_fi,
    analyze_inactivation,
    analyze_run_aps,
    build_current_protocol,
    build_protocol_from_preset,
    build_voltage_protocol,
    estimate_fi_slope,
    resolve_protocol_preset,
    simulate_current_clamp,
    simulate_voltage_clamp,
    starting_state,
)
from neuroclamp.constants import (
    PULSE_TRAIN_PROTOCOL,
    REPETITIVE_FIRING,
    SIM_SAMPLING_FREQ,
    STEADY_STATE_INACTIVATION,
    STEP_PROTOCOL,
)

#: Baseline before a current step, in ms.
_PRE_MS = 50.0


def preset_neuron(name: str, **changes: float) -> Neuron:
    """Return a preset with some parameters changed.

    Args:
        name: Key in :data:`neuroclamp.NEURON_PRESETS`.
        **changes: New values, keyed by a :class:`~neuroclamp.Neuron` field
            such as ``K_out`` or by ``g_<channel name>``.

    Returns:
        The neuron.

    Raises:
        KeyError: If a ``g_`` name matches no channel of the preset.
    """
    neuron = NEURON_PRESETS[name]()
    densities = {k[2:]: v for k, v in changes.items() if k.startswith("g_")}
    fields: dict[str, Any] = {
        k: v for k, v in changes.items() if not k.startswith("g_")
    }
    unknown = densities.keys() - {channel.name for channel in neuron.channels}
    if unknown:
        raise KeyError(f"{name} has no channel {sorted(unknown)}")
    channels = tuple(
        dataclasses.replace(c, g_max=densities.get(c.name, c.g_max))
        for c in neuron.channels
    )
    return dataclasses.replace(neuron, channels=channels, **fields)


def conductance(name: str, channel: str) -> float:
    """Return the maximal conductance of a preset's channel.

    Args:
        name: Key in :data:`neuroclamp.NEURON_PRESETS`.
        channel: Channel name.

    Returns:
        The conductance in mS/cm².

    Raises:
        KeyError: If the preset has no such channel.
    """
    return {c.name: c.g_max for c in NEURON_PRESETS[name]().channels}[channel]


def passive_resistance(neuron: Neuron) -> float:
    """Return the input resistance set by the leak channels alone.

    Args:
        neuron: The neuron.

    Returns:
        The specific input resistance in kΩ·cm².
    """
    return 1.0 / sum(c.g_max for c in neuron.channels if not c.gating_variables)


def run_current(
    neuron: Neuron,
    protocol_type: str = STEP_PROTOCOL,
    holding: float = 0.0,
    **params: Any,
) -> ClampRun:
    """Run a current-clamp protocol from the resting state.

    Args:
        neuron: The neuron.
        protocol_type: Protocol type of ``build_current_protocol``.
        holding: Holding current of a step protocol in µA/cm².
        **params: Other arguments of ``build_current_protocol``.

    Returns:
        The run.
    """
    protocol = build_current_protocol(protocol_type, holding_current=holding, **params)
    state = starting_state(neuron, holding)
    results = simulate_current_clamp(neuron, protocol.stimulus, initial_state=state)
    return ClampRun(
        neuron=neuron, protocol=protocol, results=results, initial_state=state
    )


def run_step(
    neuron: Neuron,
    current: float,
    duration: float = 500.0,
    holding: float = 0.0,
    post: float = 50.0,
) -> ClampRun:
    """Run one current step after a 50 ms baseline.

    Args:
        neuron: The neuron.
        current: Step amplitude in µA/cm², relative to the holding current.
        duration: Step duration in ms.
        holding: Holding current in µA/cm².
        post: Time simulated after the step in ms.

    Returns:
        A run with one sweep.
    """
    return run_current(
        neuron,
        holding=holding,
        min_stimulus=current,
        max_stimulus=current,
        stimulus_step=0.0,
        pre_stimulus_duration=_PRE_MS,
        stimulus_duration=duration,
        post_stimulus_duration=post,
    )


def spike_times(run: ClampRun, level: float = 0.0) -> np.ndarray:
    """Return when the voltage of the first sweep rises through a level.

    Args:
        run: A current-clamp run.
        level: The level in mV.

    Returns:
        Spike times in ms from the start of the sweep.
    """
    voltage = run.results["voltage"][0]
    rising = (voltage[:-1] < level) & (voltage[1:] >= level)
    return run.results["time"][0, 1:][rising]


def rheobase(
    neuron: Neuron, highest: float, duration: float = 500.0, precision: float = 0.01
) -> float:
    """Return the smallest current step from rest that evokes a spike.

    Args:
        neuron: A neuron that is silent at rest.
        highest: A current in µA/cm² that evokes a spike.
        duration: Step duration in ms.
        precision: Width in µA/cm² at which the bisection stops.

    Returns:
        The rheobase in µA/cm².

    Raises:
        ValueError: If the neuron fires at rest or not at ``highest``.
    """

    def fires(current: float) -> bool:
        """Return whether a step of this current evokes a spike."""
        return len(spike_times(run_step(neuron, current, duration, post=0.0))) > 0

    low = 0.0
    if fires(low) or not fires(highest):
        raise ValueError(f"no rheobase between 0 and {highest} µA/cm²")
    while highest - low > precision:
        middle = (low + highest) / 2
        if fires(middle):
            highest = middle
        else:
            low = middle
    return highest


def spontaneous_rate(neuron: Neuron) -> float:
    """Return the firing rate without injected current.

    Args:
        neuron: The neuron.

    Returns:
        The mean rate in Hz over the last 4 s of a 5 s recording, after the
        onset has settled; 0 if there are fewer than two spikes.
    """
    times = spike_times(run_step(neuron, 0.0, duration=5000.0, post=0.0))
    times = times[times >= 1000.0]
    return float(1000.0 / np.mean(np.diff(times))) if len(times) > 1 else 0.0


def fires_until_end(neuron: Neuron, current: float) -> bool:
    """Return whether a 500 ms step keeps the neuron firing until it ends.

    Args:
        neuron: The neuron.
        current: Step amplitude in µA/cm².

    Returns:
        Whether the neuron fires repeatedly and the silence after the last
        spike is at most twice the longest interval between spikes. Spikes that
        depolarization keeps from reaching 0 mV do not count.
    """
    times = spike_times(run_step(neuron, current, post=0.0))
    if len(times) < 2:
        return False
    return bool(_PRE_MS + 500.0 - times[-1] <= 2.0 * np.diff(times).max())


def rebound_spikes(neuron: Neuron, current: float) -> int:
    """Count the spikes in the 100 ms after a 500 ms hyperpolarizing step.

    Args:
        neuron: The neuron.
        current: Step amplitude in µA/cm², negative.

    Returns:
        The number of spikes.

    Raises:
        ValueError: If the neuron fires before the step ends, since later spikes
            may then not be a rebound.
    """
    times = spike_times(run_step(neuron, current, post=100.0))
    after = times > _PRE_MS + 500.0
    if not after.all():
        raise ValueError("the neuron fires before the step ends")
    return len(times)


def sag_ratio(neuron: Neuron, current: float, holding: float = 0.0) -> float:
    """Return the fraction of a hyperpolarization that relaxes back.

    Args:
        neuron: The neuron.
        current: Amplitude of a 500 ms step in µA/cm², negative.
        holding: Holding current in µA/cm².

    Returns:
        (steady state - peak) / (baseline - peak), where the steady state is
        the mean voltage over the last 50 ms of the step.

    Raises:
        ValueError: If the neuron fires before or during the step.
    """
    run = run_step(neuron, current, holding=holding, post=0.0)
    if len(spike_times(run)):
        raise ValueError("spikes distort the sag")
    time, voltage = run.results["time"][0], run.results["voltage"][0]
    baseline = voltage[time < _PRE_MS - 1.0][-1]
    step = voltage[time > _PRE_MS]
    steady = voltage[time > _PRE_MS + 450.0].mean()
    return float((steady - step.min()) / (baseline - step.min()))


def steady_resistance(neuron: Neuron, current: float) -> float:
    """Return the input resistance at the end of a 1 s current step.

    Args:
        neuron: The neuron.
        current: Step amplitude in µA/cm².

    Returns:
        The voltage change divided by the current, in kΩ·cm², where the voltage
        is averaged over the last 50 ms of the step.

    Raises:
        ValueError: If the neuron fires before or during the step.
    """
    run = run_step(neuron, current, duration=1000.0, post=0.0)
    if len(spike_times(run)):
        raise ValueError("spikes distort the resistance")
    time, voltage = run.results["time"][0], run.results["voltage"][0]
    baseline = voltage[time < _PRE_MS - 1.0][-1]
    steady = voltage[time > _PRE_MS + 950.0].mean()
    return float((steady - baseline) / current)


def adaptation_index(neuron: Neuron, current: float) -> float:
    """Return how much the firing rate falls during a 500 ms step.

    Args:
        neuron: The neuron.
        current: Step amplitude in µA/cm².

    Returns:
        (first - last) / first instantaneous firing rate.

    Raises:
        ValueError: If there are fewer than three spikes, so that the first and
            last intervals are not distinct.
    """
    times = spike_times(run_step(neuron, current, post=0.0))
    if len(times) < 3:
        raise ValueError(f"only {len(times)} spikes at {current} µA/cm²")
    intervals = np.diff(times)
    return float(1.0 - intervals[0] / intervals[-1])


def follows_pulses(
    neuron: Neuron, amplitude: float, width: float, frequency: float
) -> bool:
    """Return whether each pulse of a 200 ms train evokes one spike.

    Args:
        neuron: The neuron.
        amplitude: Pulse amplitude in µA/cm².
        width: Pulse width in ms.
        frequency: Pulse frequency in Hz.

    Returns:
        Whether there is exactly one spike between the start of each pulse and
        the start of the next. A last pulse without a full interval after it is
        left out.

    Raises:
        ValueError: If no pulse has a full interval after it.
    """
    interval = 1000.0 / frequency
    run = run_current(
        neuron,
        PULSE_TRAIN_PROTOCOL,
        pulse_amplitude=amplitude,
        pulse_width=width,
        pulse_interval=interval,
        pre_stimulus_duration=_PRE_MS,
        stimulus_duration=200.0,
        post_stimulus_duration=0.0,
    )
    stimulus, time = run.protocol.stimulus[0], run.protocol.time_ms
    starts = time[1:][(stimulus[:-1] <= 0) & (stimulus[1:] > 0)]
    edges = np.append(starts, starts[-1] + interval)
    if edges[-1] > time[-1] + 0.1:
        edges = edges[:-1]
    if len(edges) < 2:
        raise ValueError(f"the train is too short for {frequency} Hz")
    spikes_per_pulse, _ = np.histogram(spike_times(run), bins=edges)
    return bool(np.all(spikes_per_pulse == 1))


def half_width(neuron: Neuron, current: float) -> float:
    """Return the mean action potential half-width during a 500 ms step.

    Args:
        neuron: The neuron.
        current: Step amplitude in µA/cm².

    Returns:
        The half-width in ms.

    Raises:
        ValueError: If no spike has a measurable half-width.
    """
    width = analyze_run_aps(run_step(neuron, current)).mean_half_width
    if width is None:
        raise ValueError(f"no half-width at {current} µA/cm²")
    return width


def narrowest_spike() -> str:
    """Return the preset with the narrowest action potential.

    Each preset is driven by the "Repetitive Firing" protocol preset, whose
    current is adjusted to the neuron.

    Returns:
        The name of the neuron preset.

    Raises:
        ValueError: If a preset has no measurable half-width.
    """
    widths = {}
    for name in NEURON_PRESETS:
        neuron = preset_neuron(name)
        protocol = build_protocol_from_preset(REPETITIVE_FIRING, name)
        state = starting_state(neuron)
        results = simulate_current_clamp(neuron, protocol.stimulus, initial_state=state)
        run = ClampRun(
            neuron=neuron, protocol=protocol, results=results, initial_state=state
        )
        width = analyze_run_aps(run).mean_half_width
        if width is None:
            raise ValueError(f"{name} has no measurable half-width")
        widths[name] = width
    return min(widths, key=lambda name: widths[name])


def fi_slope(neuron: Neuron, lowest: float, highest: float, step: float) -> float:
    """Return the slope of the F-I curve over 500 ms steps.

    Args:
        neuron: The neuron.
        lowest: Smallest step in µA/cm².
        highest: Largest step in µA/cm².
        step: Spacing of the steps in µA/cm².

    Returns:
        The slope in Hz/(µA/cm²).

    Raises:
        ValueError: If too few steps evoke sustained firing.
    """
    run = run_current(
        neuron,
        min_stimulus=lowest,
        max_stimulus=highest,
        stimulus_step=step,
        pre_stimulus_duration=_PRE_MS,
        stimulus_duration=500.0,
        post_stimulus_duration=50.0,
    )
    fit = estimate_fi_slope(analyze_fi(run))
    if fit is None:
        raise ValueError("too few steps evoke sustained firing")
    return fit.slope


def resonance_frequency(neuron: Neuron, amplitude: float) -> float:
    """Return the frequency at which the subthreshold impedance peaks.

    Each frequency is measured with its own sinusoid around zero current, after
    1 s in which the response settles.

    Args:
        neuron: The neuron.
        amplitude: Amplitude of the sinusoids in µA/cm².

    Returns:
        The frequency in Hz, from sinusoids of 1 to 20 Hz in steps of 1 Hz.

    Raises:
        ValueError: If the neuron fires, or if the impedance has no peak
            between the lowest and the highest frequency.
    """
    frequencies = np.arange(1.0, 21.0)
    time = np.arange(0.0, 2.0, 1.0 / SIM_SAMPLING_FREQ)
    phase = 2.0 * np.pi * frequencies[:, np.newaxis] * time
    voltage = simulate_current_clamp(
        neuron, amplitude * np.sin(phase), initial_state=starting_state(neuron)
    )["voltage"]
    if voltage.max() > 0.0:
        raise ValueError("the neuron fires")
    # One second holds a whole number of cycles of every frequency.
    settled = time >= 1.0
    response = voltage[:, settled] * np.exp(-1j * phase[:, settled])
    best = int(np.argmax(np.abs(response.mean(axis=1))))
    if best in (0, len(frequencies) - 1):
        raise ValueError("no resonance")
    return float(frequencies[best])


def inactivation_midpoint(neuron: Neuron, preset: str) -> float:
    """Return the midpoint of steady-state Na⁺ inactivation.

    Args:
        neuron: The neuron.
        preset: The neuron preset whose adjustments the protocol uses.

    Returns:
        The V½ in mV of a Boltzmann fit to prepulses 5 mV apart.

    Raises:
        ValueError: If the fit does not converge.
    """
    params = resolve_protocol_preset(
        STEADY_STATE_INACTIVATION, preset, stimulus_step=5.0
    )
    del params["clamp_mode"]
    protocol = build_voltage_protocol(params.pop("protocol_type"), **params)
    results = simulate_voltage_clamp(neuron, protocol.stimulus)
    run = ClampRun(neuron=neuron, protocol=protocol, results=results)
    fit = analyze_inactivation(run).boltzmann
    if not fit.converged:
        raise ValueError("the Boltzmann fit did not converge")
    return fit.v_half


def peak_inward_voltage(neuron: Neuron, holding: float) -> float:
    """Return the command voltage that gives the largest inward current.

    Args:
        neuron: The neuron.
        holding: Holding potential in mV.

    Returns:
        The voltage in mV, from 20 ms steps 1 mV apart between -60 and 40 mV.

    Raises:
        ValueError: If the current has no inward peak in that range.
    """
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
        holding_voltage=holding,
        min_stimulus=-60.0,
        max_stimulus=40.0,
        stimulus_step=1.0,
        pre_stimulus_duration=5.0,
        stimulus_duration=20.0,
        post_stimulus_duration=0.0,
    )
    current = simulate_voltage_clamp(neuron, protocol.stimulus)["Itotal"]
    during_step = current[:, protocol.time_ms > 5.0]
    peaks = during_step.min(axis=1)
    largest = int(np.argmin(peaks))
    if peaks[largest] >= 0 or largest in (0, len(peaks) - 1):
        raise ValueError("no inward current peak between -60 and 40 mV")
    return -60.0 + float(largest)
