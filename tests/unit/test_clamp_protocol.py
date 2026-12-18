"""Tests for ClampProtocol and the functions that build one."""

from typing import Any

import numpy as np
import pytest

from neuroclamp import (
    CURRENT_CLAMP,
    CURRENT_PROTOCOLS,
    VOLTAGE_CLAMP,
    VOLTAGE_PROTOCOLS,
    ClampProtocol,
    Neuron,
    build_current_protocol,
    build_voltage_protocol,
    current_clamp_protocol,
    simulate_protocol,
    voltage_clamp_protocol,
)

FS = 10_000.0  # Hz; ms * 10 is the sample index
PRE, STIM, POST = 10.0, 30.0, 10.0
TOTAL = PRE + STIM + POST

_VC_KWARGS: dict[str, dict[str, Any]] = {
    "Inactivation": {
        "min_stimulus": -100.0,
        "max_stimulus": -40.0,
        "stimulus_step": 20.0,
    },
}


@pytest.mark.parametrize("protocol_type", CURRENT_PROTOCOLS)
def test_current_record_matches_builder(protocol_type: str) -> None:
    """Every current-clamp type keeps the builder's stimulus and one level per sweep."""
    kwargs: dict[str, Any] = {"seed": 7} if protocol_type == "Noise" else {}
    protocol = current_clamp_protocol(protocol_type, FS, **kwargs)
    expected = build_current_protocol(protocol_type, FS, **kwargs)
    np.testing.assert_array_equal(protocol.stimulus, expected)
    assert protocol.clamp_mode == CURRENT_CLAMP
    assert protocol.protocol_type == protocol_type
    assert len(protocol.step_levels) == protocol.n_sweeps
    assert protocol.prepulse_window_ms is None
    assert protocol.test_window_ms is None


@pytest.mark.parametrize("protocol_type", VOLTAGE_PROTOCOLS)
def test_voltage_record_matches_builder(protocol_type: str) -> None:
    """Every voltage-clamp type keeps the builder's stimulus and one level per sweep."""
    kwargs = _VC_KWARGS.get(protocol_type, {})
    protocol = voltage_clamp_protocol(protocol_type, FS, **kwargs)
    expected = build_voltage_protocol(protocol_type, FS, **kwargs)
    np.testing.assert_array_equal(protocol.stimulus, expected)
    assert protocol.clamp_mode == VOLTAGE_CLAMP
    assert len(protocol.step_levels) == protocol.n_sweeps


def test_current_step_family_levels_and_window() -> None:
    """A current Step family reports each step amplitude and the step window."""
    protocol = current_clamp_protocol(
        "Step", FS, min_stimulus=0.0, max_stimulus=20.0, stimulus_step=5.0
    )
    assert protocol.step_levels == pytest.approx((0.0, 5.0, 10.0, 15.0, 20.0))
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    mid = int((PRE + STIM / 2) * FS / 1000)
    np.testing.assert_array_equal(protocol.stimulus[:, mid], protocol.step_levels)


def test_single_current_step_level() -> None:
    """A single Step sweep reports its amplitude as the only level."""
    protocol = current_clamp_protocol("Step", FS, min_stimulus=3.0, max_stimulus=3.0)
    assert protocol.step_levels == (3.0,)
    assert protocol.n_sweeps == 1


def test_voltage_step_family_levels_exclude_holding() -> None:
    """A voltage Step family reports the step voltages, not the holding voltage."""
    protocol = voltage_clamp_protocol(
        "Step",
        FS,
        holding_voltage=-80.0,
        min_stimulus=-60.0,
        max_stimulus=0.0,
        stimulus_step=30.0,
    )
    assert protocol.step_levels == pytest.approx((-60.0, -30.0, 0.0))
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    assert protocol.parameters["holding_voltage"] == -80.0


@pytest.mark.parametrize(
    ("record", "mode"),
    [(current_clamp_protocol, CURRENT_CLAMP), (voltage_clamp_protocol, VOLTAGE_CLAMP)],
)
def test_ramp_has_no_levels(record: Any, mode: str) -> None:
    """A Ramp in either mode has no step level and spans the ramp window."""
    protocol = record("Ramp", FS)
    assert protocol.clamp_mode == mode
    assert protocol.step_levels == (None,)
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)


def test_chirp_window() -> None:
    """A Chirp spans its stimulus duration, or the rest of the sweep when it is 0."""
    protocol = current_clamp_protocol("Chirp", FS)
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    assert protocol.step_levels == (None,)
    filled = current_clamp_protocol("Chirp", FS, stimulus_duration=0.0)
    assert filled.stimulus_window_ms == (PRE, PRE + 0.0 + POST)


@pytest.mark.parametrize("protocol_type", ["Sinusoidal", "Noise"])
def test_periodic_and_noise_windows(protocol_type: str) -> None:
    """Sinusoidal and Noise follow the same window rule as a Chirp."""
    protocol = current_clamp_protocol(protocol_type, FS, seed=1)
    assert protocol.stimulus_window_ms == (PRE, PRE + STIM)
    filled = current_clamp_protocol(protocol_type, FS, seed=1, stimulus_duration=0.0)
    assert filled.stimulus_window_ms == (PRE, PRE + 0.0 + POST)


@pytest.mark.parametrize("record", [current_clamp_protocol, voltage_clamp_protocol])
def test_pulse_train_window_runs_to_end(record: Any) -> None:
    """A Pulse Train's window runs to the end of the recording, where its pulses do."""
    protocol = record("Pulse Train", FS)
    assert protocol.stimulus_window_ms == (PRE, TOTAL)
    assert protocol.step_levels == (None,)


def test_inactivation_windows_and_levels() -> None:
    """Inactivation reports the prepulse and test windows and the prepulse voltages."""
    protocol = voltage_clamp_protocol(
        "Inactivation",
        FS,
        test_pulse_voltage=-10.0,
        min_stimulus=-100.0,
        max_stimulus=-40.0,
        stimulus_step=20.0,
    )
    assert protocol.prepulse_window_ms == (0.0, PRE)
    assert protocol.test_window_ms == (PRE, PRE + STIM)
    assert protocol.stimulus_window_ms == protocol.test_window_ms
    assert protocol.step_levels == pytest.approx((-100.0, -80.0, -60.0, -40.0))
    np.testing.assert_array_equal(protocol.stimulus[:, 0], protocol.step_levels)


def test_parameters_include_defaults_and_are_read_only() -> None:
    """The record keeps every builder default and its parameters cannot change."""
    protocol = current_clamp_protocol("Ramp", FS, end_current=5.0)
    assert protocol.parameters["end_current"] == 5.0
    assert protocol.parameters["start_current"] == 0.0
    assert "protocol_type" not in protocol.parameters
    assert "sampling_frequency" not in protocol.parameters
    with pytest.raises(TypeError):
        protocol.parameters["end_current"] = 1.0  # ty: ignore[invalid-assignment]


def test_stimulus_is_a_read_only_copy() -> None:
    """The stored stimulus cannot be written and does not follow the caller's array."""
    stimulus = build_current_protocol("Ramp", FS)
    protocol = ClampProtocol(
        clamp_mode=CURRENT_CLAMP,
        protocol_type="Ramp",
        parameters={},
        stimulus=stimulus,
        sampling_frequency=FS,
        stimulus_window_ms=(PRE, PRE + STIM),
        step_levels=(None,),
    )
    stimulus[0, 0] = 99.0
    assert protocol.stimulus[0, 0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        protocol.stimulus[0, 0] = 1.0


def test_time_axis_matches_samples() -> None:
    """The time axis has one entry per sample and spans the whole sweep."""
    protocol = current_clamp_protocol("Step", FS)
    assert protocol.duration_ms == pytest.approx(TOTAL)
    assert protocol.time_ms.shape == (protocol.stimulus.shape[1],)
    assert protocol.time_ms[-1] == pytest.approx(TOTAL)


def test_noise_without_seed_records_a_reproducible_seed() -> None:
    """A Noise protocol without a seed records one that rebuilds the same noise."""
    protocol = current_clamp_protocol("Noise", FS)
    seed = protocol.parameters["seed"]
    assert isinstance(seed, int)
    np.testing.assert_array_equal(
        protocol.stimulus, build_current_protocol("Noise", FS, seed=seed)
    )


def test_unknown_keyword_raises_type_error() -> None:
    """A keyword the builder does not take is rejected."""
    with pytest.raises(TypeError):
        current_clamp_protocol("Step", FS, holding_voltage=-70.0)


def test_invalid_range_raises_builder_error() -> None:
    """The builder's validation still applies."""
    with pytest.raises(ValueError, match="min_stimulus"):
        current_clamp_protocol("Step", FS, min_stimulus=5.0, max_stimulus=1.0)


def _record(**overrides: Any) -> ClampProtocol:
    """Build a Ramp record directly, with some fields replaced.

    Args:
        **overrides: Fields to replace.

    Returns:
        The record.
    """
    fields: dict[str, Any] = {
        "clamp_mode": CURRENT_CLAMP,
        "protocol_type": "Ramp",
        "parameters": {},
        "stimulus": np.zeros((1, 10)),
        "sampling_frequency": FS,
        "stimulus_window_ms": (0.0, 1.0),
        "step_levels": (None,),
    }
    fields.update(overrides)
    return ClampProtocol(**fields)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"clamp_mode": "Dynamic Clamp"}, "clamp mode"),
        ({"protocol_type": "Inactivation"}, "protocol type"),
        ({"stimulus": np.zeros(10)}, "n_sweeps"),
        ({"step_levels": (None, None)}, "step levels"),
        (
            {"prepulse_window_ms": (0.0, 1.0), "test_window_ms": (1.0, 2.0)},
            "Inactivation",
        ),
        (
            {"clamp_mode": VOLTAGE_CLAMP, "protocol_type": "Inactivation"},
            "Inactivation",
        ),
    ],
)
def test_record_rejects_inconsistent_fields(
    overrides: dict[str, Any], match: str
) -> None:
    """A record whose fields contradict each other is rejected."""
    with pytest.raises(ValueError, match=match):
        _record(**overrides)


def test_simulate_protocol_rejects_other_sampling_rates(hh_model: Neuron) -> None:
    """A protocol not sampled at the simulator's rate is rejected before simulating."""
    protocol = current_clamp_protocol("Step", FS)
    with pytest.raises(ValueError, match="SIM_SAMPLING_FREQ"):
        simulate_protocol(hh_model, protocol)


def test_time_axis_follows_sampling_interval_off_grid() -> None:
    """The time axis steps by the sampling interval when the duration is off-grid."""
    protocol = current_clamp_protocol(
        "Step",
        pre_stimulus_duration=7.3,
        stimulus_duration=11.1,
        post_stimulus_duration=3.3,
    )
    np.testing.assert_allclose(np.diff(protocol.time_ms), 0.025)


def test_duration_does_not_need_parameters() -> None:
    """A record built by hand reports its duration from the stimulus."""
    protocol = _record(stimulus=np.zeros((1, 11)))
    assert protocol.duration_ms == pytest.approx(10 * 1000.0 / FS)
