"""Tests for the agent's analysis tools that need no simulation."""

import dataclasses
import inspect
from collections.abc import Callable, Iterator
from typing import Any, cast

import numpy as np
import pytest

from neuroclamp import Neuron, build_current_protocol
from neuroclamp.constants import FI_CURVE, FREQUENCY_RESPONSE, IV_CURVE
from neuroclamp_agent import ToolError, default_registry, to_jsonable
from neuroclamp_agent.registry import RunRecord
from neuroclamp_agent.results import RunSpec, RunSummary
from neuroclamp_agent.tools import (
    fi_curve,
    gv_curve,
    hyperpolarization,
    impedance,
    inactivation,
    iv_curve,
    membrane_test,
    passive_properties,
    tau_v,
)
from tests._runs import run_with_spikes

_RUN_ID = "stored"


@pytest.fixture(autouse=True)
def _stored_run() -> Iterator[None]:
    """Store a one-sweep current-clamp run, and empty the registry afterwards.

    Yields:
        Nothing.
    """
    registry = default_registry()
    registry.clear()
    spec = RunSpec(
        clamp_mode="Current Clamp",
        neuron_preset="preset",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type="Step",
        protocol_params={},
        blocked_channels=(),
        noise_seed=None,
        sampling_frequency=1000.0,
        initial_voltage=-65.0,
        initial_ca_i=None,
        neuroclamp_version="0",
    )
    protocol = build_current_protocol(
        "Step",
        sampling_frequency=1000.0,
        pre_stimulus_duration=5.0,
        stimulus_duration=10.0,
        post_stimulus_duration=5.0,
        min_stimulus=1.0,
        max_stimulus=1.0,
        stimulus_step=1.0,
    )
    summary = RunSummary(_RUN_ID, 1, 20.0, (), spec, ())
    registry.add(RunRecord(run_with_spikes(Neuron(), protocol), summary))
    yield
    registry.clear()


_ALL_TOOLS: list[Callable[..., Any]] = [
    fi_curve,
    hyperpolarization,
    passive_properties,
    iv_curve,
    gv_curve,
    inactivation,
    tau_v,
    impedance,
    membrane_test,
]


@pytest.mark.parametrize("tool", _ALL_TOOLS, ids=lambda tool: tool.__name__)
def test_unknown_run_lists_the_stored_ids(tool: Callable[..., Any]) -> None:
    """An unknown or non-string run ID gives ``unknown_run`` with the valid IDs.

    Args:
        tool: An analysis tool.
    """
    for run_id in ("missing", 7):
        result = tool(run_id)

        assert isinstance(result, ToolError)
        assert result.error == "unknown_run"
        assert result.valid_values == (_RUN_ID,)


@pytest.mark.parametrize("sweep", [True, 1.0, "0"])
def test_passive_properties_rejects_a_sweep_of_the_wrong_type(sweep: object) -> None:
    """A sweep index that is not an integer is an invalid argument.

    Args:
        sweep: A value that is not an int.
    """
    result = passive_properties(_RUN_ID, cast(Any, sweep))

    assert isinstance(result, ToolError)
    assert result.error == "invalid_argument"


@pytest.mark.parametrize("sweep", [-1, 1, 99])
def test_passive_properties_names_the_valid_sweeps(sweep: int) -> None:
    """A sweep outside the run is out of range and the message gives the range.

    Args:
        sweep: An index outside the run's single sweep.
    """
    result = passive_properties(_RUN_ID, sweep)

    assert isinstance(result, ToolError)
    assert result.error == "out_of_range"
    assert "0 to 0" in result.message


def test_gv_curve_rejects_a_non_finite_reversal_potential() -> None:
    """A reversal potential that is not a finite number is an invalid argument."""
    for bad in (True, "40", float("nan")):
        result = gv_curve(_RUN_ID, cast(Any, bad))

        assert isinstance(result, ToolError)
        assert result.error == "invalid_argument"


def test_tau_v_rejects_a_flag_that_is_not_a_bool() -> None:
    """``fit_inactivation`` must be a bool."""
    result = tau_v(_RUN_ID, fit_inactivation=cast(Any, "yes"))

    assert isinstance(result, ToolError)
    assert result.error == "invalid_argument"


def test_impedance_rejects_a_spectrum_flag_that_is_not_a_bool() -> None:
    """``spectrum`` must be a bool."""
    result = impedance(_RUN_ID, spectrum=cast(Any, 1))

    assert isinstance(result, ToolError)
    assert result.error == "invalid_argument"


def test_impedance_of_a_step_run_suggests_the_chirp_preset() -> None:
    """A run that is not a chirp is reported with the chirp preset."""
    result = impedance(_RUN_ID)

    assert isinstance(result, ToolError)
    assert result.error == "incompatible_run"
    assert "Chirp" in result.message
    assert result.suggested_protocol_presets == (FREQUENCY_RESPONSE,)


def test_membrane_test_of_a_neuron_without_leak_is_refused() -> None:
    """A neuron with no leak conductance has an unbounded input resistance."""
    registry = default_registry()
    record = registry.get(_RUN_ID)
    assert record is not None
    neuron = record.run.neuron
    no_leak = dataclasses.replace(
        neuron,
        channels=tuple(
            ch if ch.gating_variables else dataclasses.replace(ch, g_max=0.0)
            for ch in neuron.channels
        ),
    )
    summary = dataclasses.replace(record.summary, run_id="no-leak")
    registry.add(RunRecord(dataclasses.replace(record.run, neuron=no_leak), summary))

    result = membrane_test("no-leak")

    assert isinstance(result, ToolError)
    assert result.error == "incompatible_run"
    assert "no leak conductance" in result.message


def test_hyperpolarization_describes_the_sag_ratio() -> None:
    """The tool description gives the formula and the other convention."""
    description = " ".join((inspect.getdoc(hyperpolarization) or "").split())
    assert (
        "(steady_state_voltage - peak_voltage) / (baseline_voltage - peak_voltage)"
        in description
    )
    assert "1 - sag_ratio" in description


def test_hyperpolarization_returns_the_sag_ratio_with_units() -> None:
    """The JSON has each step's ratio and baseline, null for a spiking sweep."""
    registry = default_registry()
    record = registry.get(_RUN_ID)
    assert record is not None
    protocol = build_current_protocol(
        "Step",
        sampling_frequency=10_000.0,
        pre_stimulus_duration=20.0,
        stimulus_duration=100.0,
        post_stimulus_duration=20.0,
        min_stimulus=-4.0,
        max_stimulus=-2.0,
        stimulus_step=2.0,
    )
    time = protocol.time_ms
    voltage = np.full_like(time, -65.0)
    voltage[(time >= 20.0) & (time < 120.0)] = -80.0
    voltage[(time >= 20.0) & (time < 60.0)] = -85.0
    run = run_with_spikes(Neuron(), protocol, [[], [10.0]], voltages=[voltage, voltage])
    summary = dataclasses.replace(record.summary, run_id="sag")
    registry.add(RunRecord(run, summary))

    report = hyperpolarization("sag")

    assert not isinstance(report, ToolError)
    data = to_jsonable(report)
    quiet, spiking = data["result"]["points"]
    assert quiet["baseline_voltage"] == pytest.approx(-65.0)
    assert quiet["sag_ratio"] == pytest.approx(0.25)
    assert spiking["baseline_voltage"] is None
    assert spiking["sag_ratio"] is None
    units = data["units"]["result"]["points"]
    assert (units["baseline_voltage"], units["sag_ratio"]) == ("mV", "")


def test_incompatible_run_carries_the_library_message_and_presets() -> None:
    """A run the library rejects is reported with the presets that suit it."""
    result = fi_curve(_RUN_ID)

    assert isinstance(result, ToolError)
    assert result.error == "incompatible_run"
    assert result.message
    assert result.suggested_protocol_presets == (FI_CURVE,)

    result = iv_curve(_RUN_ID)

    assert isinstance(result, ToolError)
    assert result.error == "incompatible_run"
    assert IV_CURVE in result.suggested_protocol_presets
