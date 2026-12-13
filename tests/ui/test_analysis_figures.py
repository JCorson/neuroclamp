"""Tests for building a run's analysis figures in the sweep executor."""

import json
import logging
import os

import numpy as np
import pytest

# Reflex's metaclass and instance guards both require a testing environment.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_analysis_figures.py::setup")
pytest.importorskip("reflex")

from neuroclamp_ui.state import _sweep_executor  # noqa: E402
from neuroclamp_ui.state._sweep_executor import (  # noqa: E402
    _AnalysisFigures,
    _build_analysis_figures,
    _SimResult,
)


def _phase_plane_data() -> dict:
    """Return phase-plane data for one short current-clamp sweep.

    Returns:
        A dict in the shape ``_build_phase_plane_data`` produces.
    """
    voltage = np.linspace(-70.0, 30.0, 50)
    return {
        "sweeps": [
            {
                "voltage": voltage.tolist(),
                "dvdt": np.gradient(voltage).tolist(),
                "label": "100 pA",
                "color": "#1f77b4",
            }
        ]
    }


def test_build_analysis_figures_leaves_empty_data_without_a_figure() -> None:
    """A run with no analysis data has no analysis figures."""
    figures = _build_analysis_figures(_SimResult(sweeps=[], sim_token=""))
    assert figures == _AnalysisFigures()


def test_build_analysis_figures_emits_plain_json() -> None:
    """Built figures are JSON-native dicts that serialize without NumPy help."""
    figures = _build_analysis_figures(
        _SimResult(sweeps=[], sim_token="", phase_plane_data=_phase_plane_data())
    )
    phase_plane = figures.phase_plane
    assert len(phase_plane["data"]) == 1
    assert "layout" in phase_plane
    json.dumps(phase_plane, allow_nan=False)


def test_build_analysis_figures_skips_unavailable_impedance() -> None:
    """An impedance result that carries only a reason has no figure."""
    figures = _build_analysis_figures(
        _SimResult(
            sweeps=[],
            sim_token="",
            impedance_data={"unavailable_reason": "Spikes throughout the chirp"},
        )
    )
    assert figures.impedance == {}


def test_build_analysis_figures_keeps_other_figures_when_one_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A figure whose builder raises is logged and left empty; others still build.

    Args:
        monkeypatch: Replaces the F-I builder with one that raises.
        caplog: Captures the error log.
    """

    def _broken(_data: dict) -> None:
        """Raise like a plotting bug would.

        Args:
            _data: The F-I data, ignored.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("plotting bug")

    monkeypatch.setattr(_sweep_executor, "build_fi_figure", _broken)
    with caplog.at_level(logging.ERROR):
        figures = _build_analysis_figures(
            _SimResult(
                sweeps=[],
                sim_token="",
                fi_data={"stimuli": [0.1]},
                phase_plane_data=_phase_plane_data(),
            )
        )
    assert figures.fi == {}
    assert figures.phase_plane != {}
    assert "fi figure" in caplog.text
