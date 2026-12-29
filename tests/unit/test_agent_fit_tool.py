"""Tests for the arguments of the fitting tool (no simulation runs)."""

from typing import Any

import pytest

from neuroclamp.constants import CORTICAL_PYRAMIDAL, PURKINJE
from neuroclamp_agent import ToolError, fit_parameters


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"neuron_preset": "No such neuron"}, "unknown_preset"),
        ({"neuron_preset": PURKINJE}, "no_targets"),
        ({"free_parameters": {}}, "invalid_argument"),
        ({"free_parameters": {"g_nope": [0.1, 1.0]}}, "unknown_parameter"),
        ({"free_parameters": {"T": [300.0, 310.0]}}, "invalid_argument"),
        ({"free_parameters": {"g_h": [0.0, 1.0]}}, "invalid_argument"),
        ({"free_parameters": {"g_h": [1.0, 0.1]}}, "invalid_argument"),
        ({"free_parameters": {"g_h": [0.1]}}, "invalid_argument"),
        ({"free_parameters": {"g_h": 0.1}}, "invalid_argument"),
        ({"free_parameters": {"g_h": [0.1, 1e9]}}, "out_of_range"),
        ({"free_parameters": {"g_h": [1.0, 10**400]}}, "invalid_argument"),
        ({"free_parameters": {"g_h": [1.0, 5.0]}}, "out_of_range"),
        ({"start_overrides": {"g_h": 0.0}}, "out_of_range"),
        ({"start_overrides": {"g_h": -1.0}}, "out_of_range"),
        ({"metrics": []}, "invalid_argument"),
        ({"metrics": ["charm"]}, "unknown_metric"),
        ({"max_evaluations": 0}, "out_of_range"),
        ({"max_evaluations": 201}, "out_of_range"),
    ],
)
def test_arguments_that_cannot_be_fitted_are_errors(
    changes: dict[str, Any], code: str
) -> None:
    """A mistake comes back as an error record before anything is simulated.

    Args:
        changes: Arguments that replace valid ones.
        code: The expected error code.
    """
    arguments: dict[str, Any] = {
        "neuron_preset": CORTICAL_PYRAMIDAL,
        "free_parameters": {"g_h": [0.01, 1.0]},
    }
    result = fit_parameters(**(arguments | changes))

    assert isinstance(result, ToolError)
    assert result.error == code
