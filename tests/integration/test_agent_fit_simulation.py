"""Tests that the fit recovers changed presets, and what more parameters cost."""

import dataclasses

import pytest

from neuroclamp import NEURON_PRESETS
from neuroclamp.constants import CORTICAL_PYRAMIDAL
from neuroclamp_agent import FitReport, TargetReport, check_targets, fit_parameters
from neuroclamp_agent._battery import METRIC_UNITS, measure
from neuroclamp_agent._targets import Target, target_sets


@pytest.fixture
def own_targets(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Give the cortical preset its own values as targets, with narrow ranges.

    A changed preset then has a known solution: the preset's own parameters.

    Args:
        monkeypatch: Pytest patching helper.

    Returns:
        The preset's conductances, keyed by parameter name.
    """
    neuron = NEURON_PRESETS[CORTICAL_PYRAMIDAL]()
    published = target_sets()[CORTICAL_PYRAMIDAL]
    made = measure(neuron, published.conditions, METRIC_UNITS).measurements
    own = []
    for metric, measurement in made.items():
        assert measurement.value is not None
        in_mv = METRIC_UNITS[metric] == "mV"
        sd = 0.5 if in_mv else 0.025 * abs(measurement.value)
        own.append(Target(metric, measurement.value, sd, 10))
    sets = {CORTICAL_PYRAMIDAL: dataclasses.replace(published, targets=tuple(own))}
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

    report = fit_parameters(CORTICAL_PYRAMIDAL, free, changed)

    assert isinstance(report, FitReport)
    assert report.stop_reason == "targets_reached"
    assert all(metric.in_range for metric in report.metrics)
    assert not all(m.before == m.after for m in report.metrics)
    for name in changed:
        assert report.parameter_overrides[name] == pytest.approx(
            own_targets[name], rel=0.15
        )
    check = check_targets(CORTICAL_PYRAMIDAL, report.parameter_overrides)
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

    chosen = fit_parameters(CORTICAL_PYRAMIDAL, {"g_KL": everything["g_KL"]}, changed)
    assert isinstance(chosen, FitReport)
    assert chosen.stop_reason == "targets_reached"

    budget = 2 * chosen.evaluations
    every = fit_parameters(
        CORTICAL_PYRAMIDAL, everything, changed, max_evaluations=budget
    )
    assert isinstance(every, FitReport)
    assert every.stop_reason == "evaluation_limit"


def test_fit_reports_a_parameter_at_its_bound_and_unfitted_metrics(
    own_targets: dict[str, float],
) -> None:
    """With at most half its Ih, the preset gets closest to its sag at that bound.

    Args:
        own_targets: The preset's conductances.
    """
    g_h = own_targets["g_h"]
    report = fit_parameters(
        CORTICAL_PYRAMIDAL,
        {"g_h": [g_h / 5.0, g_h / 2.0]},
        {"g_h": g_h / 3.0},
        metrics=["sag_ratio"],
        max_evaluations=30,
    )

    assert isinstance(report, FitReport)
    assert report.stop_reason == "converged"
    (parameter,) = report.parameters
    assert parameter.at_bound
    assert parameter.fitted == pytest.approx(g_h / 2.0, rel=0.01)
    assert [m.metric for m in report.metrics if m.fitted] == ["sag_ratio"]
    assert len(report.metrics) > 1


def test_only_metrics_that_do_not_depend_on_cell_size_are_judged() -> None:
    """Rheobase has a verdict only if it is fitted; known deviations are named.

    Without INaP the rheobase is above the recorded range, so the verdict is a fail.
    """
    free = {"g_KL": [0.001, 1.0]}
    default = fit_parameters(CORTICAL_PYRAMIDAL, free, max_evaluations=1)
    named = fit_parameters(
        CORTICAL_PYRAMIDAL,
        free,
        {"g_NaP": 0.0},
        metrics=["rheobase"],
        max_evaluations=1,
    )

    assert isinstance(default, FitReport)
    assert isinstance(named, FitReport)
    judged = {m.metric: m.in_range for m in default.metrics}
    assert judged["input_resistance"] is None
    assert judged["rheobase"] is None
    assert judged["sag_ratio"] is not None
    assert {m.metric: m.known_deviation for m in default.metrics} == {
        target.metric: target.known_deviation
        for target in target_sets()[CORTICAL_PYRAMIDAL].targets
    }
    assert {m.metric: m.in_range for m in named.metrics}["rheobase"] is False


def test_fit_starts_from_the_neuron_that_check_targets_measures() -> None:
    """The values before the fit are those with the start overrides, also for T."""
    start = {"g_h": 0.1, "T": 310.15}
    report = fit_parameters(
        CORTICAL_PYRAMIDAL,
        {"g_h": [0.01, 0.5]},
        start,
        metrics=["sag_ratio"],
        max_evaluations=1,
    )
    check = check_targets(CORTICAL_PYRAMIDAL, start)

    assert isinstance(report, FitReport)
    assert isinstance(check, TargetReport)
    assert report.temperature == check.temperature == 310.15
    expected = {r.metric: r.value for r in check.results}
    assert {m.metric: m.before for m in report.metrics} == pytest.approx(expected)
