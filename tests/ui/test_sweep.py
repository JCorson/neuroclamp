"""Tests for the Sweep data model (neuroclamp_ui/sweep.py)."""

import pickle

import numpy as np
import pytest
from pydantic import ValidationError

from neuroclamp.constants import CURRENT_CLAMP
from neuroclamp_ui.sweep import Sweep

_N = 40


def _make_result(n: int = _N) -> np.ndarray:
    """Return a structured simulation result with a current and a gate.

    Args:
        n: Number of time points.

    Returns:
        A structured array with time, voltage, Itotal, INa and m fields.
    """
    names = ("time", "voltage", "Itotal", "INa", "m")
    result = np.empty(n, dtype=np.dtype([(name, np.float64) for name in names]))
    result["time"] = np.linspace(0.0, 10.0, n)
    result["voltage"] = -65.0 + np.sin(np.linspace(0.0, 3.0, n))
    result["Itotal"] = np.linspace(-1.0, 1.0, n)
    result["INa"] = np.linspace(0.0, -2.0, n)
    result["m"] = np.linspace(0.05, 0.9, n)
    return result


def _make_sweep() -> Sweep:
    """Return a current-clamp sweep built from ``_make_result``.

    Returns:
        A populated Sweep.
    """
    return Sweep.from_result(
        _make_result(), np.ones(_N), "s1", "#123456", CURRENT_CLAMP
    )


def test_from_result_traces_are_float64_arrays_matching_columns() -> None:
    """Each trace is a 1-D float64 array equal to its result column."""
    result = _make_result()
    s = Sweep.from_result(result, np.ones(_N), "s1", "", CURRENT_CLAMP)
    for trace, expected in [
        (s.time, result["time"]),
        (s.voltage, result["voltage"]),
        (s.total_current, result["Itotal"]),
        (s.channel_currents["INa"], result["INa"]),
        (s.channel_gating["m"], result["m"]),
        (s.stimulus, np.ones(_N)),
    ]:
        assert isinstance(trace, np.ndarray)
        assert trace.dtype == np.float64
        assert trace.ndim == 1
        np.testing.assert_array_equal(trace, expected)
    assert s.dvdt.shape == (_N,)


def test_from_result_is_detached_from_the_result() -> None:
    """Changing the result after building the sweep leaves the sweep intact."""
    result = _make_result()
    stim = np.ones(_N)
    s = Sweep.from_result(result, stim, "s1", "", CURRENT_CLAMP)
    result["voltage"][:] = 0.0
    result["INa"][:] = 0.0
    stim[:] = 5.0
    assert s.voltage[0] == pytest.approx(-65.0)
    assert s.channel_currents["INa"][-1] == pytest.approx(-2.0)
    assert s.stimulus[0] == pytest.approx(1.0)


def test_traces_are_read_only() -> None:
    """Writing into a sweep trace raises instead of silently mutating it."""
    s = _make_sweep()
    with pytest.raises(ValueError):
        s.voltage[0] = 0.0
    with pytest.raises(ValueError):
        s.channel_gating["m"][0] = 0.0


def test_constructor_accepts_lists_and_tuples() -> None:
    """Lists and tuples passed to the constructor become float64 arrays."""
    s = Sweep(
        label="a",
        color="",
        time=[0, 1, 2],
        voltage=(1.0, 2.0, 3.0),
        dvdt=[],
        total_current=[0.0, 0.0, 0.0],
        stimulus=[0.0, 1.0, 0.0],
        clamp_mode=CURRENT_CLAMP,
        channel_gating={"m": [0.1, 0.2, 0.3]},
    )
    assert isinstance(s.time, np.ndarray)
    assert s.time.dtype == np.float64
    np.testing.assert_array_equal(s.voltage, [1.0, 2.0, 3.0])
    assert s.dvdt.size == 0
    np.testing.assert_array_equal(s.channel_gating["m"], [0.1, 0.2, 0.3])


def test_two_dimensional_trace_is_rejected() -> None:
    """A trace that is not one-dimensional fails validation."""
    with pytest.raises(ValidationError):
        Sweep(
            label="a",
            color="",
            time=[[0.0, 1.0]],
            voltage=[],
            dvdt=[],
            total_current=[],
            stimulus=[],
            clamp_mode=CURRENT_CLAMP,
        )


def test_model_dump_gives_lists() -> None:
    """``model_dump`` serializes traces, including channel traces, as lists."""
    dumped = _make_sweep().model_dump()
    assert isinstance(dumped["voltage"], list)
    assert isinstance(dumped["voltage"][0], float)
    assert isinstance(dumped["channel_currents"]["INa"], list)


def test_json_round_trip_gives_equal_sweep() -> None:
    """A sweep dumped to JSON and validated back equals the original."""
    s = _make_sweep()
    assert Sweep.model_validate_json(s.model_dump_json()) == s


def test_pickle_round_trip_gives_equal_sweep() -> None:
    """A sweep survives a pickle round trip unchanged."""
    s = _make_sweep()
    assert pickle.loads(pickle.dumps(s)) == s


@pytest.mark.parametrize("protocol", [4, 5])
def test_traces_stay_read_only_after_unpickling(protocol: int) -> None:
    """Unpickled traces are read-only whatever the pickle protocol.

    Args:
        protocol: Pickle protocol; 4 is what Reflex uses for state.
    """
    s = pickle.loads(pickle.dumps(_make_sweep(), protocol=protocol))
    with pytest.raises(ValueError):
        s.voltage[0] = 0.0
    with pytest.raises(ValueError):
        s.channel_currents["INa"][0] = 0.0


def test_equality_compares_trace_values() -> None:
    """Equal sweeps compare equal; one differing sample makes them unequal."""
    a = _make_sweep()
    b = _make_sweep()
    assert a == b
    voltage = a.voltage.copy()
    voltage[3] += 1.0
    assert a != a.model_copy(update={"voltage": voltage})
    gating = {"m": a.channel_gating["m"][:-1]}
    assert a != a.model_copy(update={"channel_gating": gating})
    assert a != "not a sweep"


def test_equality_treats_nan_samples_as_equal() -> None:
    """Sweeps whose traces contain NaN at the same samples compare equal."""
    voltage = np.array([np.nan, -65.0, np.nan])
    a = Sweep(
        label="a",
        color="",
        time=[0.0, 1.0, 2.0],
        voltage=voltage,
        dvdt=[],
        total_current=[],
        stimulus=[],
        clamp_mode=CURRENT_CLAMP,
    )
    assert a == a.model_copy()
