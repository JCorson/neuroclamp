"""Tests for requests the run tools reject before simulating anything."""

import inspect
from typing import Any, get_args

import pytest

from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CHIRP_PROTOCOL,
    CURRENT_PROTOCOLS,
    IV_CURVE,
    NOISE_PROTOCOL,
    PULSE_TRAIN_PROTOCOL,
    RAMP_PROTOCOL,
    SINUSOIDAL_PROTOCOL,
    SQUID_GIANT_AXON,
    VOLTAGE_PROTOCOLS,
)
from neuroclamp.protocols.builders import (
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp_agent import ToolError, run_current_clamp, run_voltage_clamp
from neuroclamp_agent.tools.simulation import CurrentProtocolType, VoltageProtocolType


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"neuron_preset": "Nope"}, "unknown_preset"),
        ({"protocol_preset": "Nope"}, "unknown_protocol_preset"),
        ({"protocol_preset": IV_CURVE}, "wrong_clamp_mode"),
        (
            {"protocol_preset": ACTION_POTENTIAL, "protocol_type": RAMP_PROTOCOL},
            "invalid_protocol",
        ),
        ({"protocol_type": "Sawtooth"}, "invalid_protocol"),
        ({"min_stimulus": 5.0, "max_stimulus": 1.0}, "invalid_protocol"),
        ({"parameter_overrides": {"g_Foo": 1.0}}, "unknown_parameter"),
        ({"parameter_overrides": {"g_K": -1.0}}, "out_of_range"),
        ({"parameter_overrides": {"K_out": 500.0}}, "out_of_range"),
        ({"parameter_overrides": {"T": float("nan")}}, "out_of_range"),
        ({"stimulus_duration": -5.0}, "out_of_range"),
        ({"protocol_type": NOISE_PROTOCOL, "noise_seed": -1}, "out_of_range"),
        ({"stimulus_duration": 60_000.0}, "out_of_range"),
        ({"min_stimulus": float("inf")}, "out_of_range"),
        (
            {"min_stimulus": 0.0, "max_stimulus": 10.0, "stimulus_step": 1e-308},
            "out_of_range",
        ),
        (
            {
                "stimulus_duration": 2000.0,
                "min_stimulus": 0.0,
                "max_stimulus": 40.0,
                "stimulus_step": 1.0,
            },
            "out_of_range",
        ),
        (
            {"protocol_type": PULSE_TRAIN_PROTOCOL, "pulse_interval": 0.0},
            "out_of_range",
        ),
        ({"protocol_type": SINUSOIDAL_PROTOCOL, "frequency": 0.0}, "out_of_range"),
        ({"protocol_type": CHIRP_PROTOCOL, "stimulus_duration": 0.0}, "out_of_range"),
        (
            {"min_stimulus": 0.0, "max_stimulus": 63.5, "stimulus_step": 1.0},
            "out_of_range",
        ),
        ({"neuron_preset": ["x"]}, "invalid_argument"),
        ({"protocol_preset": 3}, "invalid_argument"),
        ({"min_stimulus": "5"}, "invalid_argument"),
        ({"min_stimulus": True}, "invalid_argument"),
        ({"protocol_type": NOISE_PROTOCOL, "noise_seed": "42"}, "invalid_argument"),
        ({"protocol_type": NOISE_PROTOCOL, "noise_seed": 1.5}, "invalid_argument"),
        ({"noise_seed": 5}, "invalid_protocol"),
        ({"parameter_overrides": "C_m"}, "invalid_argument"),
        ({"parameter_overrides": {"T_ref": 300.0}}, "unknown_parameter"),
    ],
)
def test_run_current_clamp_rejects_bad_requests(
    kwargs: dict[str, Any], error: str
) -> None:
    """A bad request comes back as an error record instead of raising.

    Args:
        kwargs: Tool arguments that differ from a valid squid request.
        error: Expected error code.
    """
    request: dict[str, Any] = {"neuron_preset": SQUID_GIANT_AXON} | kwargs

    result = run_current_clamp(**request)

    assert isinstance(result, ToolError)
    assert result.error == error
    assert result.message


def test_run_voltage_clamp_rejects_an_extreme_voltage() -> None:
    """A command voltage outside ±200 mV is rejected."""
    result = run_voltage_clamp(SQUID_GIANT_AXON, holding_voltage=-500.0)

    assert isinstance(result, ToolError)
    assert result.error == "out_of_range"


@pytest.mark.parametrize(
    "tool, builder",
    [
        (run_current_clamp, build_current_protocol),
        (run_voltage_clamp, build_voltage_protocol),
    ],
)
def test_run_tool_offers_every_builder_argument(tool: Any, builder: Any) -> None:
    """Each tool exposes every argument of its protocol builder.

    Args:
        tool: A run tool.
        builder: The protocol builder behind it.
    """
    expected = set(inspect.signature(builder).parameters)
    expected -= {"sampling_frequency", "seed"}

    assert expected <= set(inspect.signature(tool).parameters)


@pytest.mark.parametrize(
    "literal, names",
    [
        (CurrentProtocolType, CURRENT_PROTOCOLS),
        (VoltageProtocolType, VOLTAGE_PROTOCOLS),
    ],
)
def test_protocol_type_hints_name_the_library_protocols(
    literal: Any, names: list[str]
) -> None:
    """The waveform types a tool accepts are the ones the library builds.

    Args:
        literal: The tool's ``protocol_type`` hint.
        names: The library's list of waveform types for that clamp mode.
    """
    assert list(get_args(literal)) == names
