"""Tests of the measurement battery against independent measurements."""

import dataclasses

import numpy as np
import pytest

from neuroclamp import NEURON_PRESETS, Neuron
from neuroclamp.constants import (
    CORTICAL_PYRAMIDAL,
    FAST_SPIKING_INTERNEURON,
    PURKINJE,
    SQUID_GIANT_AXON,
)
from neuroclamp_agent._battery import METRIC_UNITS, Conditions, measure
from tests.agent_evals._ground_truth import (
    preset_neuron,
    rheobase,
    run_step,
    sag_ratio,
    spike_times,
)


def _conditions(neuron: Neuron) -> Conditions:
    """Return recording conditions at the neuron's own temperature.

    Args:
        neuron: The neuron.

    Returns:
        The conditions.
    """
    return Conditions(
        step_duration=500.0,
        deflection=7.5,
        dvdt_threshold=20.0,
        temperature=neuron.T,
    )


def _value(preset: str, metric: str, **changes: float) -> float | None:
    """Measure one metric of a changed preset.

    Args:
        preset: Neuron preset name.
        metric: The metric.
        **changes: Parameters to change.

    Returns:
        The value.
    """
    neuron = preset_neuron(preset, **changes)
    return measure(neuron, _conditions(neuron), [metric]).measurements[metric].value


@pytest.mark.parametrize(
    ("preset", "highest"), [(CORTICAL_PYRAMIDAL, 2.0), (FAST_SPIKING_INTERNEURON, 40.0)]
)
def test_rheobase_matches_a_bisection(preset: str, highest: float) -> None:
    """The rheobase in pA is that of an independent search, times the area.

    Args:
        preset: Neuron preset name.
        highest: A current that evokes a spike, in µA/cm².
    """
    neuron = preset_neuron(preset)
    assert neuron.area_cm2 is not None
    expected = rheobase(neuron, highest, precision=0.001) * neuron.area_cm2 * 1e6

    assert _value(preset, "rheobase") == pytest.approx(expected, rel=0.02)


def test_sag_is_measured_at_the_set_deflection() -> None:
    """Sag and resistance match those of the step that gives 7.5 mV."""
    neuron = preset_neuron(CORTICAL_PYRAMIDAL)
    run = run_step(neuron, -0.809, post=0.0)
    time, voltage = run.results["time"][0], run.results["voltage"][0]
    assert voltage[0] - voltage.min() == pytest.approx(7.5, rel=0.02)
    assert neuron.area_cm2 is not None

    # The two calculations average the steady state over different windows.
    assert _value(CORTICAL_PYRAMIDAL, "sag_ratio") == pytest.approx(
        sag_ratio(neuron, -0.809), rel=0.05
    )
    steady = voltage[time > 500.0].mean()
    resistance = (steady - voltage[0]) / -0.809 / neuron.area_cm2 * 1e-3
    assert _value(CORTICAL_PYRAMIDAL, "input_resistance") == pytest.approx(
        resistance, rel=0.05
    )


def test_sag_is_found_when_deflection_is_not_proportional_to_current() -> None:
    """A squid axon with little leak still gets its 7.5 mV step.

    Its K⁺ channels close on hyperpolarization, so a small increase in current
    has a large effect, and scaling the current alone swings around the step.
    """
    leaks = [
        c for c in preset_neuron(SQUID_GIANT_AXON).channels if not c.gating_variables
    ]
    weaker = {f"g_{c.name}": 0.2 * c.g_max for c in leaks}

    assert _value(SQUID_GIANT_AXON, "sag_ratio", **weaker) == pytest.approx(
        0.0, abs=0.02
    )


def test_spike_is_measured_as_on_the_raw_trace() -> None:
    """Threshold and half-width match those read directly off the trace."""
    neuron = preset_neuron(CORTICAL_PYRAMIDAL)
    assert neuron.area_cm2 is not None
    current = _value(CORTICAL_PYRAMIDAL, "rheobase")
    assert current is not None
    run = run_step(neuron, current / neuron.area_cm2 * 1e-6)
    time, voltage = run.results["time"][0], run.results["voltage"][0]
    peak = int(voltage.argmax())
    fast = np.flatnonzero(np.gradient(voltage, time)[:peak] >= 20.0)
    threshold = voltage[fast[0]]
    wide = np.flatnonzero(voltage >= (threshold + voltage[peak]) / 2.0)

    assert _value(CORTICAL_PYRAMIDAL, "spike_threshold") == pytest.approx(
        threshold, abs=1.0
    )
    # Each edge read off the trace can be one 0.025 ms sample away.
    assert _value(CORTICAL_PYRAMIDAL, "half_width") == pytest.approx(
        time[wide[-1]] - time[wide[0]], abs=0.06
    )


def test_cooling_widens_the_spike() -> None:
    """The neuron is simulated at the recording temperature."""
    neuron = preset_neuron(FAST_SPIKING_INTERNEURON)
    warm = _conditions(neuron)
    cool = dataclasses.replace(warm, temperature=304.15)

    widths = [
        measure(neuron, conditions, ["half_width"]).measurements["half_width"].value
        for conditions in (warm, cool)
    ]

    assert widths[0] is not None and widths[1] is not None
    assert widths[1] > 1.5 * widths[0]


def test_sag_disappears_without_ih() -> None:
    """Blocking Ih removes the sag, as ZD7288 does."""
    blocked = _value(CORTICAL_PYRAMIDAL, "sag_ratio", g_h=0.0)

    assert blocked is not None
    assert blocked == pytest.approx(0.0, abs=0.02)


@pytest.mark.parametrize("preset", [CORTICAL_PYRAMIDAL, FAST_SPIKING_INTERNEURON])
def test_charging_a_membrane_without_sodium_channels_is_not_a_spike(
    preset: str,
) -> None:
    """A cell without Na⁺ channels has no rheobase, however large the current.

    Args:
        preset: Neuron preset name.
    """
    metrics = ["rheobase", "spike_threshold", "half_width"]
    neuron = preset_neuron(preset, g_Na=0.0)

    made = measure(neuron, _conditions(neuron), metrics).measurements

    assert sorted(made) == sorted(metrics)
    for measurement in made.values():
        assert measurement.value is None
        assert measurement.undefined_reason


def test_spike_that_grows_steeply_with_current_is_a_spike() -> None:
    """A squid axon with few channels has a rheobase, though its spike is graded.

    Its peak rises by 40 mV over 3% of the current instead of at one current.
    """
    weak = {"g_Na": 43.8, "g_K": 18.1, "g_NaL": 0.1, "g_KL": 0.29}

    assert _value(SQUID_GIANT_AXON, "half_width", **weak) is not None


def test_pacemaker_has_only_a_time_constant() -> None:
    """A cell that fires on its own has no rest to measure the others from."""
    neuron = NEURON_PRESETS[PURKINJE]()
    assert len(spike_times(run_step(neuron, 0.0))) > 0

    made = measure(neuron, _conditions(neuron), METRIC_UNITS).measurements

    assert sorted(made) == sorted(METRIC_UNITS)
    assert [name for name, m in made.items() if m.value is not None] == [
        "time_constant"
    ]


def test_absolute_values_need_a_membrane_area() -> None:
    """A preset without an area still gives the values that need none."""
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    assert neuron.area_cm2 is None

    made = measure(neuron, _conditions(neuron), ["rheobase", "half_width"]).measurements

    assert made["rheobase"].value is None
    assert made["half_width"].value is not None


def test_spike_at_the_voltage_limit_is_undefined() -> None:
    """A membrane of 0.1 µF/cm² overshoots the limit, but its sag is still valid."""
    neuron = preset_neuron(CORTICAL_PYRAMIDAL, C_m=0.1)

    made = measure(neuron, _conditions(neuron), ["sag_ratio", "half_width"])

    assert made.measurements["sag_ratio"].value is not None
    assert "limit" in (made.measurements["half_width"].undefined_reason or "")


def test_only_the_recordings_a_metric_needs_are_made() -> None:
    """The sweep count covers the recordings made, and an unknown metric is an error."""
    neuron = preset_neuron(CORTICAL_PYRAMIDAL)

    assert measure(neuron, _conditions(neuron), ["resting_potential"]).sweep_count == 0
    assert measure(neuron, _conditions(neuron), ["time_constant"]).sweep_count == 1
    with pytest.raises(ValueError, match="charm"):
        measure(neuron, _conditions(neuron), ["charm"])
