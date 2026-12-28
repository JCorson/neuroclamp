"""Tests that the fit recovers changed presets, and what more parameters cost."""

import dataclasses

import pytest

from neuroclamp import NEURON_PRESETS
from neuroclamp_agent import FitReport, TargetReport, check_targets, fit_parameters
from neuroclamp_agent._battery import METRIC_UNITS, measure
from neuroclamp_agent._targets import Target, target_sets

_CORTICAL = "Cortical Pyramidal Neuron"


@pytest.fixture
def own_targets(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Give the cortical preset its own values as targets, with narrow ranges.

    A changed preset then has a known solution: the preset's own parameters.

    Args:
        monkeypatch: Pytest patching helper.

    Returns:
        The preset's conductances, keyed by parameter name.
    """
    neuron = NEURON_PRESETS[_CORTICAL]()
    published = target_sets()[_CORTICAL]
    made = measure(neuron, published.conditions, METRIC_UNITS).measurements
    own = []
    for metric, measurement in made.items():
        assert measurement.value is not None
        in_mv = METRIC_UNITS[metric] == "mV"
        sd = 0.5 if in_mv else 0.025 * abs(measurement.value)
        own.append(Target(metric, measurement.value, sd, 10))
    sets = {_CORTICAL: dataclasses.replace(published, targets=tuple(own))}
    monkeypatch.setattr("neuroclamp_agent.tools.targets.target_sets", lambda: sets)
    return {f"g_{channel.name}": channel.g_max for channel in neuron.channels}


def _around(value: float) -> list[float]:
    """Return bounds of a fifth and five times a value.

    Args:
        value: The value.

    Returns:
        The bounds.
    """
    return [value / 5.0, value * 5.0]


def test_fit_recovers_a_changed_preset(own_targets: dict[str, float]) -> None:
    """Ih and leak that were changed are fitted back, and the check agrees.

    Args:
        own_targets: The preset's conductances.
    """
    changed = {"g_h": own_targets["g_h"] * 0.4, "g_KL": own_targets["g_KL"] * 1.6}
    free = {name: _around(value) for name, value in changed.items()}

    report = fit_parameters(_CORTICAL, free, changed)

    assert isinstance(report, FitReport)
    assert report.stop_reason == "targets_reached"
    assert all(metric.in_range for metric in report.metrics)
    assert not all(m.before == m.after for m in report.metrics)
    for name in changed:
        assert report.parameter_overrides[name] == pytest.approx(
            own_targets[name], rel=0.15
        )
    check = check_targets(_CORTICAL, report.parameter_overrides)
    assert isinstance(check, TargetReport)
    assert {r.metric: r.value for r in check.results} == {
        m.metric: m.after for m in report.metrics
    }


def test_freeing_the_right_parameter_costs_fewer_simulations(
    own_targets: dict[str, float],
) -> None:
    """Fitting only what was changed takes a fraction of the sweeps.

    Args:
        own_targets: The preset's conductances.
    """
    changed = {"g_KL": own_targets["g_KL"] * 1.6}
    everything = {n: _around(changed.get(n, v)) for n, v in own_targets.items()}

    chosen = fit_parameters(_CORTICAL, {"g_KL": everything["g_KL"]}, changed)
    assert isinstance(chosen, FitReport)
    assert chosen.stop_reason == "targets_reached"

    budget = 2 * chosen.evaluations
    every = fit_parameters(_CORTICAL, everything, changed, max_evaluations=budget)
    assert isinstance(every, FitReport)
    assert every.stop_reason == "evaluation_limit"


def test_fit_reports_a_parameter_at_its_bound_and_unfitted_metrics() -> None:
    """Sag alone cannot be fixed with too little room, and the report says so."""
    report = fit_parameters(
        _CORTICAL, {"g_h": [0.2, 0.4]}, metrics=["sag_ratio"], max_evaluations=30
    )

    assert isinstance(report, FitReport)
    assert report.stop_reason != "targets_reached"
    (parameter,) = report.parameters
    assert parameter.at_bound
    assert [m.metric for m in report.metrics if m.fitted] == ["sag_ratio"]
    assert len(report.metrics) > 1
