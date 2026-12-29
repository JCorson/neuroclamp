"""Tests of ``check_targets`` on the presets that have published values."""

import pytest

from neuroclamp.constants import CORTICAL_PYRAMIDAL, FAST_SPIKING_INTERNEURON
from neuroclamp_agent import TargetReport, check_targets, default_registry
from neuroclamp_agent.results import TargetResult


@pytest.mark.parametrize("preset", [CORTICAL_PYRAMIDAL, FAST_SPIKING_INTERNEURON])
def test_report_repeats_exactly_and_stores_no_run(preset: str) -> None:
    """Checking a preset is deterministic and leaves the run registry alone.

    Args:
        preset: Neuron preset name.
    """
    before = default_registry().ids()
    report = check_targets(preset)

    assert isinstance(report, TargetReport)
    assert report == check_targets(preset)
    assert report.sweep_count > 0
    assert default_registry().ids() == before


def _results(preset: str, **overrides: float) -> dict[str, TargetResult]:
    """Check a preset and return its results by metric.

    Args:
        preset: Neuron preset name.
        **overrides: Parameters to override.

    Returns:
        The results.
    """
    report = check_targets(preset, overrides)
    assert isinstance(report, TargetReport)
    return {result.metric: result for result in report.results}


def test_override_changes_the_judgment() -> None:
    """Little Ih gives a sag in range, and a large K⁺ leak a rest that fails."""
    sag = _results(CORTICAL_PYRAMIDAL, g_h=0.02)["sag_ratio"]
    rest = _results(CORTICAL_PYRAMIDAL, g_KL=0.5)["resting_potential"]

    assert sag.value is not None
    assert sag.low <= sag.value <= sag.high
    assert sag.status != "fail"
    assert rest.value is not None
    assert rest.value < rest.low
    assert rest.status == "fail"


def test_temperature_override_replaces_the_recording_temperature() -> None:
    """Warming to 37 °C narrows the fast-spiking interneuron's spike."""
    report = check_targets(FAST_SPIKING_INTERNEURON, {"T": 310.15})
    assert isinstance(report, TargetReport)
    assert report.temperature == 310.15

    recorded = _results(FAST_SPIKING_INTERNEURON)["half_width"].value
    warm = _results(FAST_SPIKING_INTERNEURON, T=310.15)["half_width"].value
    assert recorded is not None
    assert warm is not None
    assert warm < 0.8 * recorded
