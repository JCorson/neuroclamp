"""Tests of ``check_targets`` on the presets that have published values."""

import pytest

from neuroclamp_agent import TargetReport, check_targets, default_registry
from neuroclamp_agent.results import TargetResult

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


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        (
            _FAST_SPIKING,
            {
                "resting_potential": "known_deviation",
                "time_constant": "known_deviation",
                "spike_threshold": "pass",
                "half_width": "known_deviation",
                "input_resistance": "informational",
                "rheobase": "informational",
            },
        ),
        (
            _CORTICAL,
            {
                "resting_potential": "pass",
                "sag_ratio": "known_deviation",
                "spike_threshold": "pass",
                "half_width": "pass",
                "input_resistance": "informational",
                "rheobase": "informational",
            },
        ),
    ],
)
def test_statuses_of_the_shipped_presets(preset: str, expected: dict[str, str]) -> None:
    """A preset gets no worse, and a deviation that is resolved is taken off the list.

    Args:
        preset: Neuron preset name.
        expected: Status of each metric.
    """
    results = _results(preset)

    assert {metric: r.status for metric, r in results.items()} == expected
    for result in results.values():
        if result.status == "known_deviation":
            assert result.known_deviation is not None
            assert result.known_deviation.issue


def test_override_changes_the_judgment() -> None:
    """Less Ih resolves the cortical sag, and more makes it fail.

    The reason describes the unmodified preset, so it is left out of both.
    """
    for g_h, status in ((0.02, "resolved_deviation"), (0.4, "fail")):
        sag = _results(_CORTICAL, g_h=g_h)["sag_ratio"]
        assert sag.status == status
        assert sag.known_deviation is None


def test_temperature_override_replaces_the_recording_temperature() -> None:
    """At its own 37 °C the fast-spiking interneuron has a narrow spike."""
    report = check_targets(_FAST_SPIKING, {"T": 310.15})
    assert isinstance(report, TargetReport)

    assert report.temperature == 310.15
    assert _results(_FAST_SPIKING, T=310.15)["half_width"].status == (
        "resolved_deviation"
    )
