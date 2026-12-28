"""Tests of ``check_targets`` on the presets that have published values."""

import pytest

from neuroclamp_agent import TargetReport, check_targets, default_registry

_CORTICAL = "Cortical Pyramidal Neuron"
_FAST_SPIKING = "Fast-Spiking Interneuron"


@pytest.mark.parametrize("preset", [_CORTICAL, _FAST_SPIKING])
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


def test_override_changes_the_judgment() -> None:
    """Less Ih resolves the cortical sag, and more makes it fail."""
    statuses = []
    for g_h in (0.02, 0.3, 0.5):
        report = check_targets(_CORTICAL, {"g_h": g_h})
        assert isinstance(report, TargetReport)
        statuses += [r.status for r in report.results if r.metric == "sag_ratio"]

    assert statuses == ["resolved_deviation", "known_deviation", "fail"]
