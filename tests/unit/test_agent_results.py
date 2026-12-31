"""Tests for the agent's JSON conversion and units block (no simulation runs)."""

import dataclasses
import inspect
import json
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, get_type_hints

import pytest

from neuroclamp.analysis import FIPoint
from neuroclamp.analysis.units import MV, UNITLESS
from neuroclamp.constants import (
    CURRENT_CLAMP,
    FI_CURVE,
    PURKINJE,
    SQUID_GIANT_AXON,
    STEP_PROTOCOL,
    THALAMIC_RELAY,
    VOLTAGE_CLAMP,
)
from neuroclamp.presets import NEURON_PRESET_NAMES
from neuroclamp.protocols.builders import (
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp_agent import (
    ToolError,
    describe_preset,
    describe_protocol_preset,
    list_presets,
    list_protocol_presets,
    results,
    to_jsonable,
)
from neuroclamp_agent._parameter_units import protocol_units
from neuroclamp_agent.results import RunSpec, RunSummary, SweepSummary, _runtime_units

R = TypeVar("R")


@dataclass(frozen=True)
class _Envelope(Generic[R]):
    """A generic record holding a library record.

    Attributes:
        result: The held record.
        count: A count.
        more: Further records.
        optional: A record, or ``None``.
    """

    result: R
    count: int = 0
    more: tuple[R, ...] = ()
    optional: R | None = None


def _summary() -> RunSummary:
    """Build a run summary with one voltage-clamp sweep.

    Returns:
        The summary.
    """
    spec = RunSpec(
        clamp_mode=VOLTAGE_CLAMP,
        neuron_preset="preset",
        parameter_overrides={},
        protocol_preset=None,
        protocol_type=STEP_PROTOCOL,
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
        describe_protocol_preset(FI_CURVE, THALAMIC_RELAY),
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
    assert units["concentrations"] == dict.fromkeys(detail["concentrations"], "mM")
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
        fires_throughout=True,
    )

    units = _runtime_units(_Envelope(point))

    assert units["result"]["current_step"] == "µA/cm²"
    assert units["result"]["mean_firing_rate"] == "Hz"
    assert "count" not in units
    assert "more" not in units

    units = _runtime_units(_Envelope(None, more=(point,), optional=point))
    assert units["more"]["current_step"] == "µA/cm²"
    assert units["optional"]["mean_firing_rate"] == "Hz"


def test_runtime_units_of_a_plain_record_match_declared_units() -> None:
    """Without type variables the block is the declared one."""
    assert _runtime_units(describe_preset(SQUID_GIANT_AXON))["start_voltage"] == "mV"
    assert MV["unit"] == "mV"
    assert UNITLESS["unit"] == ""


# Numeric fields with no declared unit, and what gives their unit instead.
_UNITS_FROM_VALUES = {
    ("SweepSummary", "stimulus"),  # the run's clamp mode
    ("PresetDetail", "protocol_adjustments"),  # the parameter name
    ("ProtocolPresetDetail", "base_params"),
    ("ProtocolPresetDetail", "effective_params"),
    ("RunSpec", "parameter_overrides"),
    ("RunSpec", "protocol_params"),
    ("RunSpec", "noise_seed"),  # an identifier, not a quantity
    ("TargetReport", "parameter_overrides"),
    ("FitReport", "parameter_overrides"),
    ("KnownDeviation", "limit"),  # the unit of the TargetResult that holds it
}


def _holds_numbers(hint: Any) -> bool:
    """Return whether a type hint contains ``int`` or ``float`` at any depth.

    Args:
        hint: A resolved type hint.

    Returns:
        ``True`` for a number and for a container or union with numbers.
    """
    return hint in (int, float) or any(
        _holds_numbers(arg) for arg in getattr(hint, "__args__", ())
    )


def test_every_numeric_field_has_a_unit() -> None:
    """A numeric field declares its unit unless it is a listed exception.

    A record with its own ``unit`` field states the unit beside its numbers.
    """
    missing = set()
    for cls in vars(results).values():
        if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
            continue
        if cls.__module__ != results.__name__:
            continue
        hints = get_type_hints(cls)
        if "unit" in hints:
            continue
        missing |= {
            (cls.__name__, field.name)
            for field in dataclasses.fields(cls)
            if _holds_numbers(hints[field.name]) and "unit" not in field.metadata
        }

    assert missing == _UNITS_FROM_VALUES


@pytest.mark.parametrize(
    ("clamp_mode", "unit"), [(CURRENT_CLAMP, "µA/cm²"), (VOLTAGE_CLAMP, "mV")]
)
def test_sweep_stimulus_unit_follows_the_clamp_mode(clamp_mode: str, unit: str) -> None:
    """A sweep's stimulus is a current density or a voltage.

    Args:
        clamp_mode: The run's clamp mode.
        unit: The expected unit.
    """
    summary = _summary()
    spec = dataclasses.replace(
        summary.spec,
        clamp_mode=clamp_mode,
        parameter_overrides={"T": 300.0, "g_K": 36.0},
        protocol_params={"stimulus_duration": 30.0, "max_stimulus": 20.0},
    )

    units = to_jsonable(dataclasses.replace(summary, spec=spec))["units"]

    assert units["sweeps"]["stimulus"] == unit
    assert units["sweeps"]["v_min"] == "mV"
    assert units["spec"]["parameter_overrides"] == {"T": "K", "g_K": "mS/cm²"}
    assert units["spec"]["protocol_params"] == {
        "stimulus_duration": "ms",
        "max_stimulus": unit,
    }


@pytest.mark.parametrize(
    ("clamp_mode", "builder"),
    [
        (CURRENT_CLAMP, build_current_protocol),
        (VOLTAGE_CLAMP, build_voltage_protocol),
    ],
)
def test_every_builder_value_has_a_unit(clamp_mode: str, builder: Any) -> None:
    """No protocol builder argument is missing from the unit table.

    Args:
        clamp_mode: The builder's clamp mode.
        builder: The protocol builder.
    """
    names = set(inspect.signature(builder).parameters) - {
        "protocol_type",
        "sampling_frequency",
        "seed",
    }

    assert set(protocol_units(clamp_mode, names)) == names


def test_protocol_values_have_a_unit_per_key() -> None:
    """Preset values and a neuron's adjustments carry one unit per key."""
    detail = to_jsonable(describe_protocol_preset(FI_CURVE, THALAMIC_RELAY))
    for key in ("base_params", "effective_params"):
        assert set(detail["units"][key]) == set(detail[key])
    assert detail["units"]["base_params"]["stimulus_duration"] == "ms"
    assert detail["units"]["base_params"]["max_stimulus"] == "µA/cm²"

    preset = to_jsonable(describe_preset(THALAMIC_RELAY))
    adjusted = preset["units"]["protocol_adjustments"][FI_CURVE]
    assert adjusted["post_stimulus_duration"] == "ms"
