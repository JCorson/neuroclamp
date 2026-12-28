"""Tests of the measurement battery against independent measurements."""

import pytest

from neuroclamp import NEURON_PRESETS
from neuroclamp_agent._battery import METRIC_UNITS, Conditions, measure
from tests.agent_evals._ground_truth import (
    preset_neuron,
    rheobase,
    run_step,
    sag_ratio,
    spike_times,
    steady_resistance,
)

_CORTICAL = "Cortical Pyramidal Neuron"
_FAST_SPIKING = "Fast-Spiking Interneuron"
_CONDITIONS = Conditions(step_duration=500.0, deflection=7.5, dvdt_threshold=20.0)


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
    return measure(neuron, _CONDITIONS, [metric]).measurements[metric].value


@pytest.mark.parametrize(
    ("preset", "highest"), [(_CORTICAL, 2.0), (_FAST_SPIKING, 40.0)]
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
    neuron = preset_neuron(_CORTICAL)
    voltage = run_step(neuron, -0.603, post=0.0).results["voltage"][0]
    assert voltage[0] - voltage.min() == pytest.approx(7.5, rel=0.02)
    assert neuron.area_cm2 is not None

    # The two calculations average the steady state over different windows.
    assert _value(_CORTICAL, "sag_ratio") == pytest.approx(
        sag_ratio(neuron, -0.603), rel=0.1
    )
    # The independent step lasts 1 s, over which Ih goes on lowering the resistance.
    late = steady_resistance(neuron, -0.603) / neuron.area_cm2 * 1e-3
    assert _value(_CORTICAL, "input_resistance") == pytest.approx(late, rel=0.35)


def test_sag_disappears_without_ih() -> None:
    """Blocking Ih removes most of the sag, as ZD7288 does."""
    blocked = _value(_CORTICAL, "sag_ratio", g_h=0.0)

    assert blocked is not None
    assert blocked < 0.2


def test_charging_a_membrane_without_sodium_channels_is_not_a_spike() -> None:
    """A cell without Na⁺ channels has no rheobase, however large the current."""
    metrics = ["rheobase", "spike_threshold", "half_width"]
    neuron = preset_neuron(_FAST_SPIKING, g_Na=0.0)

    made = measure(neuron, _CONDITIONS, metrics).measurements

    assert sorted(made) == sorted(metrics)
    for measurement in made.values():
        assert measurement.value is None
        assert measurement.undefined_reason


def test_pacemaker_has_only_a_time_constant() -> None:
    """A cell that fires on its own has no rest to measure the others from."""
    neuron = NEURON_PRESETS["Purkinje Neuron"]()
    assert len(spike_times(run_step(neuron, 0.0))) > 0

    made = measure(neuron, _CONDITIONS, METRIC_UNITS).measurements

    assert sorted(made) == sorted(METRIC_UNITS)
    assert [name for name, m in made.items() if m.value is not None] == [
        "time_constant"
    ]


def test_absolute_values_need_a_membrane_area() -> None:
    """A preset without an area still gives the values that need none."""
    neuron = NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
    assert neuron.area_cm2 is None

    made = measure(neuron, _CONDITIONS, ["rheobase", "half_width"]).measurements

    assert made["rheobase"].value is None
    assert made["half_width"].value is not None
