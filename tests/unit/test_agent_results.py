"""Tests for the agent's JSON conversion and units block (no simulation runs)."""

import json
from dataclasses import dataclass
from typing import Generic, TypeVar

import pytest

from neuroclamp.analysis import FIPoint
from neuroclamp.analysis._units import MV, UNITLESS
from neuroclamp.constants import PURKINJE, SQUID_GIANT_AXON, THALAMIC_RELAY
from neuroclamp.presets import NEURON_PRESET_NAMES
from neuroclamp_agent import (
    ToolError,
    describe_preset,
    describe_protocol_preset,
    list_presets,
    list_protocol_presets,
    to_jsonable,
)
from neuroclamp_agent.results import RunSpec, RunSummary, SweepSummary, _runtime_units

R = TypeVar("R")


@dataclass(frozen=True)
class _Envelope(Generic[R]):
    """A generic record holding a library record.

    Attributes:
        result: The held record.
        count: A count.
    """

    result: R
    count: int = 0


def _summary() -> RunSummary:
    """Build a run summary with one voltage-clamp sweep.

    Returns:
        The summary.
    """
    spec = RunSpec(
        clamp_mode="Voltage Clamp",
        neuron_preset="preset",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type="Step",
        protocol_params={},
        blocked_channels=(),
        noise_seed=None,
        sampling_frequency=40_000.0,
        initial_voltage=-65.0,
        initial_ca_i=None,
        neuroclamp_version="0",
    )
    sweep = SweepSummary(0, -10.0, None, -70.0, 20.0, -5.0, 3.0)
    return RunSummary("r1", 1, 30.0, (sweep,), spec, ())


def test_records_convert_with_strict_json() -> None:
    """Every kind of agent record serializes with NaN and infinity rejected."""
    records: list[object] = [
        _summary(),
        ToolError("unknown_run", "no such run", ("a",)),
        list_presets(),
        list_protocol_presets(),
        describe_protocol_preset("F-I Curve", THALAMIC_RELAY),
    ]
    records += [describe_preset(name) for name in NEURON_PRESET_NAMES]

    for record in records:
        json.dumps(to_jsonable(record), allow_nan=False)


def test_run_summary_units_block_is_nested_like_the_values() -> None:
    """The units block names each field's unit once per record type."""
    converted = to_jsonable(_summary())

    assert "duration_ms" not in converted
    assert converted["duration"] == pytest.approx(30.0)
    assert converted["units"]["duration"] == "ms"
    assert converted["units"]["sweep_count"] == ""
    assert converted["units"]["sweeps"]["v_min"] == "mV"
    assert converted["units"]["sweeps"]["i_total_max"] == "µA/cm²"
    assert converted["units"]["spec"]["sampling_frequency"] == "Hz"
    assert converted["units"]["spec"]["initial_ca_i"] == "mM"
    assert "units" not in converted["sweeps"][0]


def test_preset_detail_units_cover_channels_and_calcium() -> None:
    """Channel, calcium and concentration fields carry their symbols."""
    detail = to_jsonable(describe_preset(PURKINJE))
    units = detail["units"]

    assert units["channels"]["g_max"] == "mS/cm²"
    assert units["channels"]["reversal_potential"] == "mV"
    assert units["calcium_dynamics"]["alpha_ca"] == "mM/(µA/cm²·ms)"
    assert units["calcium_dynamics"]["tau_ca"] == "ms"
    assert units["calcium_dynamics"]["ca_rest"] == "mM"
    assert units["concentrations"] == "mM"
    assert units["temperature"] == "K"
    assert units["capacitance"] == "µF/cm²"
    assert units["q10"] == ""
    assert detail["temperature"] > 0


def test_tool_error_and_lists_have_no_units_block() -> None:
    """Records without numeric fields omit the ``"units"`` key."""
    assert "units" not in to_jsonable(ToolError("e", "m"))
    assert "units" not in to_jsonable(list_presets())
    assert "units" not in to_jsonable(list_protocol_presets())


def test_runtime_units_follow_a_type_variable_field() -> None:
    """A field typed with a type variable takes the held record's units."""
    point = FIPoint(
        current_step=10.0,
        spike_count=3,
        pre_stimulus_spike_count=0,
        mean_firing_rate=25.0,
        initial_firing_rate=40.0,
        steady_state_firing_rate=float("nan"),
    )

    units = _runtime_units(_Envelope(point))

    assert units["result"]["current_step"] == "µA/cm²"
    assert units["result"]["mean_firing_rate"] == "Hz"
    assert "count" not in units


def test_runtime_units_of_a_plain_record_match_declared_units() -> None:
    """Without type variables the block is the declared one."""
    assert _runtime_units(describe_preset(SQUID_GIANT_AXON))["start_voltage"] == "mV"
    assert MV["unit"] == "mV"
    assert UNITLESS["unit"] == ""
