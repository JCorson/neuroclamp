"""Tests for starting a simulation from an explicit ``initial_state``.

This powers the continuous simulation loop in the UI, carrying terminal
neuron state across loop iterations to provide true physiological continuity.
"""

import numpy as np
import pytest

from neuroclamp.clamp_simulations import (
    ClampState,
    _initialize_gating_variables,
    simulate_current_clamp,
    simulate_voltage_clamp,
)
from neuroclamp.constants import SIM_SAMPLING_FREQ


def _make_steps(duration_ms: float, current: float = 0.0) -> np.ndarray:
    """Return a constant-current array for the given duration.

    Args:
        duration_ms: Duration of the stimulus in milliseconds.
        current: Constant current value in µA/cm².

    Returns:
        NumPy array of current values at the simulation sampling rate.
    """
    num_steps = int(duration_ms / (1000.0 / SIM_SAMPLING_FREQ)) + 1
    return np.full(num_steps, current)


def _make_voltage_steps(duration_ms: float, voltage: float = -70.0) -> np.ndarray:
    """Return a constant-voltage array for the given duration.

    Args:
        duration_ms: Duration of the command in milliseconds.
        voltage: Constant voltage value in mV.

    Returns:
        NumPy array of voltage values at the simulation sampling rate.
    """
    num_steps = int(duration_ms / (1000.0 / SIM_SAMPLING_FREQ)) + 1
    return np.full(num_steps, voltage)


# ---------------------------------------------------------------------------
# Current clamp initial_state tests
# ---------------------------------------------------------------------------


def test_cc_initial_state_voltage_continuity(hh_model):
    """Terminal V of run 1 equals initial V at t=0 of run 2.

    Splitting a simulation into two halves and passing terminal state as
    initial conditions must produce seamless continuity at the junction.
    """
    stimulus = _make_steps(10.0, current=20.0)

    df1 = simulate_current_clamp(hh_model, stimulus)

    last_V = float(df1["voltage"][-1])
    assert df1.dtype.names is not None
    gating_cols = [
        col
        for col in df1.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    last_gating = {col: float(df1[col][-1]) for col in gating_cols}

    df2 = simulate_current_clamp(
        hh_model, stimulus, initial_state=ClampState(V=last_V, gating=last_gating)
    )

    assert df2["voltage"][0] == pytest.approx(last_V)


def test_cc_initial_state_gating_continuity(hh_model):
    """Terminal gating state of run 1 equals initial gating state at t=0 of run 2.

    Verifies that all classic gating variables (n, m, h) are faithfully
    carried forward.
    """
    stimulus = _make_steps(10.0, current=20.0)

    df1 = simulate_current_clamp(hh_model, stimulus)

    # Map HH variable names as column names
    assert df1.dtype.names is not None
    gating_cols = [
        col
        for col in df1.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    last_gating = {col: float(df1[col][-1]) for col in gating_cols}

    df2 = simulate_current_clamp(
        hh_model,
        stimulus,
        initial_state=ClampState(V=float(df1["voltage"][-1]), gating=last_gating),
    )

    for col, val in last_gating.items():
        assert df2[col][0] == pytest.approx(val, abs=1e-9)


def test_cc_initial_state_split_matches_full_run(hh_model):
    """Splitting a run in two via ``initial_state`` reproduces a single full run.

    Concatenating a first-half run (fresh initial conditions) with a second-half
    run (carrying terminal state) must match a single full run over the same
    total duration.
    """
    half = _make_steps(5.0, current=0.0)  # zero current so state is stable
    full = _make_steps(10.0, current=0.0)

    df_full = simulate_current_clamp(hh_model, full)

    df1 = simulate_current_clamp(hh_model, half)
    assert df1.dtype.names is not None
    gating_cols = [
        col
        for col in df1.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    last_gating = {col: float(df1[col][-1]) for col in gating_cols}

    df2 = simulate_current_clamp(
        hh_model,
        half,
        initial_state=ClampState(V=float(df1["voltage"][-1]), gating=last_gating),
    )

    # The terminal values of the split run and the full run must match.
    assert df2["voltage"][-1] == pytest.approx(df_full["voltage"][-1], abs=1e-6)
    for col in gating_cols:
        assert df2[col][-1] == pytest.approx(df_full[col][-1], abs=1e-6)


def test_cc_initial_state_empty_raises(hh_model):
    """An empty stimulus is rejected when an initial state is given.

    Ensures that the same input validation as simulate_current_clamp is
    preserved in the ``initial_state`` path.
    """
    gating = _initialize_gating_variables(hh_model, hh_model.v_rest)
    with pytest.raises(ValueError, match="must not be empty"):
        simulate_current_clamp(
            hh_model,
            np.array([]),
            initial_state=ClampState(V=hh_model.v_rest, gating=gating),
        )


def test_cc_initial_state_mismatched_gating_keys_raises(hh_model):
    """Passing gating_state with wrong keys raises ValueError.

    Guards against a stale gating dict from a different neuron (e.g. after a
    neuron switch mid-iteration in continuous mode) silently corrupting the
    simulation.  The check must fail loudly rather than leave index 0
    uninitialized or silently drop values.
    """
    gating = _initialize_gating_variables(hh_model, hh_model.v_rest)
    bad = {**gating, "r": 0.5}  # extra key absent from HH gating variables
    with pytest.raises(ValueError, match="initial_state.gating keys do not match"):
        simulate_current_clamp(
            hh_model,
            _make_steps(1.0),
            initial_state=ClampState(V=hh_model.v_rest, gating=bad),
        )

    del gating[next(iter(gating))]  # drop one required key
    with pytest.raises(ValueError, match="initial_state.gating keys do not match"):
        simulate_current_clamp(
            hh_model,
            _make_steps(1.0),
            initial_state=ClampState(V=hh_model.v_rest, gating=gating),
        )


# ---------------------------------------------------------------------------
# Voltage clamp initial_state tests
# ---------------------------------------------------------------------------


def test_vc_initial_state_gating_continuity(hh_model):
    """Terminal gating state of run 1 equals initial gating state at t=0 of run 2.

    Verifies that voltage clamp gating state is faithfully carried forward.
    """
    protocol = _make_voltage_steps(10.0, voltage=0.0)  # depolarized hold

    df1 = simulate_voltage_clamp(hh_model, protocol)

    assert df1.dtype.names is not None
    gating_cols = [
        col
        for col in df1.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    last_gating = {col: float(df1[col][-1]) for col in gating_cols}

    df2 = simulate_voltage_clamp(
        hh_model,
        protocol,
        initial_state=ClampState(V=float(protocol[0]), gating=last_gating),
    )

    for col, val in last_gating.items():
        assert df2[col][0] == pytest.approx(val, abs=1e-9)


def test_vc_initial_state_split_matches_full_run(hh_model):
    """Splitting a voltage clamp run in two via ``initial_state`` matches a full run.

    Concatenating first-half and second-half runs via ``initial_state`` must reproduce
    the terminal state of a single full-duration run.
    """
    hold = -70.0  # holding at rest — stable, easy to reproduce
    half = _make_voltage_steps(5.0, voltage=hold)
    full = _make_voltage_steps(10.0, voltage=hold)

    df_full = simulate_voltage_clamp(hh_model, full)

    df1 = simulate_voltage_clamp(hh_model, half)
    assert df1.dtype.names is not None
    gating_cols = [
        col
        for col in df1.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    last_gating = {col: float(df1[col][-1]) for col in gating_cols}

    df2 = simulate_voltage_clamp(
        hh_model, half, initial_state=ClampState(V=float(half[0]), gating=last_gating)
    )

    for col in gating_cols:
        assert df2[col][-1] == pytest.approx(df_full[col][-1], abs=1e-6)


def test_vc_initial_state_empty_raises(hh_model):
    """An empty protocol is rejected when an initial state is given.

    Ensures that the same input validation as simulate_voltage_clamp is
    preserved in the ``initial_state`` path.
    """
    gating = _initialize_gating_variables(hh_model, hh_model.v_rest)
    with pytest.raises(ValueError, match="must not be empty"):
        simulate_voltage_clamp(
            hh_model,
            np.array([]),
            initial_state=ClampState(V=hh_model.v_rest, gating=gating),
        )


def test_vc_initial_state_mismatched_gating_keys_raises(hh_model):
    """Passing gating_state with wrong keys raises ValueError.

    Same contract as the current-clamp variant: the set of gating keys must
    match the neuron's gating variables exactly, otherwise we would corrupt
    index 0 of the gating arrays.
    """
    gating = _initialize_gating_variables(hh_model, hh_model.v_rest)
    bad = {**gating, "r": 0.5}
    with pytest.raises(ValueError, match="initial_state.gating keys do not match"):
        simulate_voltage_clamp(
            hh_model,
            _make_voltage_steps(1.0),
            initial_state=ClampState(V=hh_model.v_rest, gating=bad),
        )

    del gating[next(iter(gating))]
    with pytest.raises(ValueError, match="initial_state.gating keys do not match"):
        simulate_voltage_clamp(
            hh_model,
            _make_voltage_steps(1.0),
            initial_state=ClampState(V=hh_model.v_rest, gating=gating),
        )


# ---------------------------------------------------------------------------
# Multi-iteration sequential initial_state tests (continuous loop simulation)
# ---------------------------------------------------------------------------


def _extract_terminal_cc_state(df, hh_model):
    """Return (last_V, last_gating_dict) from a current-clamp result DataFrame."""
    gating_cols = [
        col
        for col in df.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    last_V = float(df["voltage"][-1])
    last_gating = {col: float(df[col][-1]) for col in gating_cols}
    return last_V, last_gating


def _extract_terminal_vc_state(df, hh_model):
    """Return last_gating_dict from a voltage-clamp result DataFrame."""
    gating_cols = [
        col
        for col in df.dtype.names
        if col in {gv.name for gv in hh_model.all_gating_variables}
    ]
    return {col: float(df[col][-1]) for col in gating_cols}


def test_cc_three_iteration_loop_state_continuity(hh_model):
    """Three chained CC resumed calls maintain junction continuity.

    Simulates three consecutive iterations of the continuous loop.  At each
    junction the terminal voltage and gating state of iteration N must equal
    the initial voltage and gating state at t=0 of iteration N+1.
    """
    stimulus = _make_steps(5.0, current=15.0)

    # Iteration 1 — fresh start
    df1 = simulate_current_clamp(hh_model, stimulus)
    last_V1, last_gating1 = _extract_terminal_cc_state(df1, hh_model)

    # Iteration 2 — carry forward from iteration 1
    df2 = simulate_current_clamp(
        hh_model, stimulus, initial_state=ClampState(V=last_V1, gating=last_gating1)
    )
    assert df2["voltage"][0] == pytest.approx(last_V1)
    for col, val in last_gating1.items():
        assert df2[col][0] == pytest.approx(val, abs=1e-9)

    last_V2, last_gating2 = _extract_terminal_cc_state(df2, hh_model)

    # Iteration 3 — carry forward from iteration 2
    df3 = simulate_current_clamp(
        hh_model, stimulus, initial_state=ClampState(V=last_V2, gating=last_gating2)
    )
    assert df3["voltage"][0] == pytest.approx(last_V2)
    for col, val in last_gating2.items():
        assert df3[col][0] == pytest.approx(val, abs=1e-9)


def test_cc_three_iteration_loop_matches_full_run(hh_model):
    """Three chained CC iterations match a single equivalent full run.

    Running three back-to-back resumed iterations over a zero-current
    stimulus must produce the same terminal state as a single run of three
    times the duration (zero current keeps the membrane at rest throughout).
    """
    segment = _make_steps(5.0, current=0.0)
    full = _make_steps(15.0, current=0.0)

    df_full = simulate_current_clamp(hh_model, full)

    df1 = simulate_current_clamp(hh_model, segment)
    last_V1, last_gating1 = _extract_terminal_cc_state(df1, hh_model)

    df2 = simulate_current_clamp(
        hh_model, segment, initial_state=ClampState(V=last_V1, gating=last_gating1)
    )
    last_V2, last_gating2 = _extract_terminal_cc_state(df2, hh_model)

    df3 = simulate_current_clamp(
        hh_model, segment, initial_state=ClampState(V=last_V2, gating=last_gating2)
    )
    last_V3, last_gating3 = _extract_terminal_cc_state(df3, hh_model)

    gating_cols = list(last_gating3.keys())
    assert last_V3 == pytest.approx(float(df_full["voltage"][-1]), abs=1e-6)
    for col in gating_cols:
        assert last_gating3[col] == pytest.approx(float(df_full[col][-1]), abs=1e-6)


def test_vc_three_iteration_loop_state_continuity(hh_model):
    """Three chained VC resumed calls maintain junction continuity.

    Simulates three consecutive voltage-clamp iterations.  At each junction
    the terminal gating state of iteration N must equal the initial gating
    state at t=0 of iteration N+1.
    """
    protocol = _make_voltage_steps(5.0, voltage=-20.0)

    # Iteration 1 — fresh start
    df1 = simulate_voltage_clamp(hh_model, protocol)
    last_gating1 = _extract_terminal_vc_state(df1, hh_model)

    # Iteration 2
    df2 = simulate_voltage_clamp(
        hh_model,
        protocol,
        initial_state=ClampState(V=float(protocol[0]), gating=last_gating1),
    )
    for col, val in last_gating1.items():
        assert df2[col][0] == pytest.approx(val, abs=1e-9)

    last_gating2 = _extract_terminal_vc_state(df2, hh_model)

    # Iteration 3
    df3 = simulate_voltage_clamp(
        hh_model,
        protocol,
        initial_state=ClampState(V=float(protocol[0]), gating=last_gating2),
    )
    for col, val in last_gating2.items():
        assert df3[col][0] == pytest.approx(val, abs=1e-9)


def test_vc_three_iteration_loop_matches_full_run(hh_model):
    """Three chained VC iterations match a single equivalent full run.

    Running three back-to-back resumed iterations at the holding voltage
    must produce the same terminal gating state as a single run of three times
    the duration.
    """
    hold = -70.0
    segment = _make_voltage_steps(5.0, voltage=hold)
    full = _make_voltage_steps(15.0, voltage=hold)

    df_full = simulate_voltage_clamp(hh_model, full)

    df1 = simulate_voltage_clamp(hh_model, segment)
    last_gating1 = _extract_terminal_vc_state(df1, hh_model)

    df2 = simulate_voltage_clamp(
        hh_model,
        segment,
        initial_state=ClampState(V=float(segment[0]), gating=last_gating1),
    )
    last_gating2 = _extract_terminal_vc_state(df2, hh_model)

    df3 = simulate_voltage_clamp(
        hh_model,
        segment,
        initial_state=ClampState(V=float(segment[0]), gating=last_gating2),
    )
    last_gating3 = _extract_terminal_vc_state(df3, hh_model)

    for col in last_gating3:
        assert last_gating3[col] == pytest.approx(float(df_full[col][-1]), abs=1e-6)
