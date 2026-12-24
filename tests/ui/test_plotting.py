"""Unit tests for the neuroclamp_ui.plotting package.

Covers Sweep.from_result, build_figure, and compute_trace_visibility_map.
All are pure functions with no Reflex dependency.
"""

import json
from collections import Counter
from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import pytest
from plotly.subplots import make_subplots

from neuroclamp_ui.constants import (
    CC_VOLTAGE_COLOR,
    STIMULUS_COLOR,
    STORED_TRACE_COLORS,
)
from neuroclamp_ui.plotting import (
    TraceVisibility,
    build_fi_figure,
    build_figure,
    build_hyperpolarization_figure,
    build_inactivation_figure,
    build_phase_plane_figure,
    build_stored_traces,
    build_tau_v_figure,
    compute_trace_visibility_map,
    response_legend_state,
)
from neuroclamp_ui.plotting.traces import _ROW_AXES, _time_axis
from neuroclamp_ui.sweep import Sweep

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_N = 50  # default number of time points for test simulation results


def _make_result(
    extra_cols: dict[str, list[float]] | None = None,
    n: int = _N,
) -> np.ndarray:
    """Return a minimal simulation result structured array with classic fields.

    Args:
        extra_cols: Additional fields to include beyond the classic set.
        n: Number of time points.

    Returns:
        A structured array with time and classic simulation fields.
    """
    t = np.linspace(0.0, 50.0, n)
    fields = [
        ("time", np.float64),
        ("voltage", np.float64),
        ("Itotal", np.float64),
        ("INa", np.float64),
        ("IK", np.float64),
        ("INaL", np.float64),
        ("IKL", np.float64),
        ("n", np.float64),
        ("m", np.float64),
        ("h", np.float64),
    ]
    if extra_cols:
        for name in extra_cols:
            fields.append((name, np.float64))
    result = np.empty(n, dtype=np.dtype(fields))
    result["time"] = t
    result["voltage"] = np.full(n, -65.0)
    result["Itotal"] = np.zeros(n)
    result["INa"] = np.zeros(n)
    result["IK"] = np.zeros(n)
    result["INaL"] = np.zeros(n)
    result["IKL"] = np.zeros(n)
    result["n"] = np.full(n, 0.3)
    result["m"] = np.full(n, 0.05)
    result["h"] = np.full(n, 0.6)
    if extra_cols:
        for name, values in extra_cols.items():
            result[name] = values
    return result


def _make_stimulus(n: int = _N) -> np.ndarray:
    """Return a zero stimulus array of length n.

    Args:
        n: Number of time points.

    Returns:
        A NumPy array of zeros.
    """
    return np.zeros(n)


def _make_sweep(
    label: str = "sweep",
    color: str = "#888888",
    mode: str = "Current Clamp",
    n: int = _N,
    extra_cols: dict[str, list[float]] | None = None,
) -> Sweep:
    """Construct a Sweep via from_result for use in figure tests.

    Args:
        label: Sweep label string.
        color: Hex color string.
        mode: Clamp mode string.
        n: Number of time points.
        extra_cols: Extra fields to include.

    Returns:
        A fully-populated Sweep instance.
    """
    result = _make_result(extra_cols=extra_cols, n=n)
    stim = _make_stimulus(n)
    return Sweep.from_result(result, stim, label, color, mode)


# ---------------------------------------------------------------------------
# Sweep.from_result — classic column classification
# ---------------------------------------------------------------------------


def test_from_result_classic_columns_are_populated() -> None:
    """Classic columns are stored correctly in the Sweep fields."""
    df = _make_result()
    stim = _make_stimulus()
    s = Sweep.from_result(df, stim, "A", "#fff", "Current Clamp")
    assert len(s.voltage) == _N
    assert len(s.channel_currents["INa"]) == _N
    assert len(s.channel_currents["IK"]) == _N
    assert len(s.channel_currents["INaL"]) == _N
    assert len(s.channel_currents["IKL"]) == _N
    assert len(s.total_current) == _N
    assert len(s.channel_gating["n"]) == _N
    assert len(s.channel_gating["m"]) == _N
    assert len(s.channel_gating["h"]) == _N


def test_from_result_time_field_stored() -> None:
    """The time field is stored as the time axis."""
    result = _make_result()
    stim = _make_stimulus()
    s = Sweep.from_result(result, stim, "", "", "Current Clamp")
    assert s.time == pytest.approx(result["time"].tolist())


def test_from_result_stimulus_stored() -> None:
    """The stimulus array is stored as sweep.stimulus."""
    stim = np.linspace(0, 10, _N)
    df = _make_result()
    s = Sweep.from_result(df, stim, "", "", "Current Clamp")
    assert s.stimulus == pytest.approx(stim.tolist())


def test_from_result_no_extra_columns_gives_only_core_currents_and_hh_gates() -> None:
    """Classify classic columns into channel_currents and channel_gating.

    With only classic columns ``channel_currents`` holds the four HH-classic
    core entries and ``channel_gating`` holds n/m/h.
    """
    s = Sweep.from_result(_make_result(), _make_stimulus(), "", "", "Current Clamp")
    assert set(s.channel_currents.keys()) == {"INa", "IK", "INaL", "IKL"}
    assert set(s.channel_gating.keys()) == {"n", "m", "h"}


def test_from_result_i_prefix_goes_to_channel_currents() -> None:
    """Extra columns starting with I are placed in channel_currents."""
    extra = {"Ih": [0.5] * _N}
    s = Sweep.from_result(
        _make_result(extra_cols=extra), _make_stimulus(), "", "", "CC"
    )
    assert "Ih" in s.channel_currents
    assert s.channel_currents["Ih"] == pytest.approx([0.5] * _N)


def test_from_result_i_prefix_key_is_column_name() -> None:
    """The column name is used as-is as the key in channel_currents."""
    extra = {"IKa": list(np.zeros(_N))}
    s = Sweep.from_result(
        _make_result(extra_cols=extra), _make_stimulus(), "", "", "CC"
    )
    assert "IKa" in s.channel_currents


def test_from_result_non_current_extra_goes_to_channel_gating() -> None:
    """Extra columns not starting with I are placed in channel_gating."""
    extra = {"r": list(np.full(_N, 0.4))}
    s = Sweep.from_result(
        _make_result(extra_cols=extra), _make_stimulus(), "", "", "CC"
    )
    assert "r" in s.channel_gating
    assert "r" not in s.channel_currents
    assert s.channel_gating["r"] == pytest.approx([0.4] * _N)


def test_from_result_multiple_extra_columns_classified() -> None:
    """Multiple extra columns are each classified into the correct dict."""
    extra = {
        "IKa": list(np.ones(_N)),
        "a": list(np.full(_N, 0.1)),
        "b": list(np.full(_N, 0.9)),
    }
    s = Sweep.from_result(
        _make_result(extra_cols=extra), _make_stimulus(), "", "", "CC"
    )
    assert "IKa" in s.channel_currents
    # n, m, h come from the base classic result; a, b are the new extras.
    assert {"a", "b"}.issubset(s.channel_gating.keys())


def test_from_result_missing_classic_field_returns_empty_array() -> None:
    """When a classic field is absent the corresponding Sweep field is empty."""
    base = _make_result()
    # Build a structured array without the "voltage" field
    assert base.dtype.names is not None
    names = [f for f in base.dtype.names if f != "voltage"]
    result = np.empty(len(base), dtype=np.dtype([(n, np.float64) for n in names]))
    for n in names:
        result[n] = base[n]
    s = Sweep.from_result(result, _make_stimulus(), "", "", "Current Clamp")
    assert s.voltage.size == 0


def test_from_result_current_clamp_mode_stored() -> None:
    """clamp_mode is stored verbatim from the mode argument."""
    s = Sweep.from_result(_make_result(), _make_stimulus(), "", "", "Current Clamp")
    assert s.clamp_mode == "Current Clamp"


def test_from_result_voltage_clamp_mode_stored() -> None:
    """clamp_mode is stored correctly for Voltage Clamp."""
    s = Sweep.from_result(_make_result(), _make_stimulus(), "", "", "Voltage Clamp")
    assert s.clamp_mode == "Voltage Clamp"


def test_from_result_label_and_color_stored() -> None:
    """Label and color are stored verbatim."""
    s = Sweep.from_result(_make_result(), _make_stimulus(), "My Label", "#abcdef", "CC")
    assert s.label == "My Label"
    assert s.color == "#abcdef"


# ---------------------------------------------------------------------------
# build_figure — return type and subplot structure
# ---------------------------------------------------------------------------


def _all_flags_true() -> TraceVisibility:
    """Return a TraceVisibility with every flag set to True.

    Returns:
        A TraceVisibility instance with every flag enabled.  Per-channel
        and per-gate dict fields are left as empty defaults, which
        ``build_figure`` interprets as "show all".
    """
    return TraceVisibility(voltage=True, total_current=True)


def _figure(*args: Any, **kwargs: Any) -> go.Figure:
    """Return build_figure's figure dict loaded into Plotly graph objects.

    Loading the dict runs Plotly's property validation over every trace and
    the layout, and lets tests read properties as attributes.

    Args:
        *args: Positional arguments for ``build_figure``.
        **kwargs: Keyword arguments for ``build_figure``.

    Returns:
        The figure as a ``go.Figure``.
    """
    return go.Figure(build_figure(*args, **kwargs))


def test_build_figure_returns_plain_figure_dict() -> None:
    """build_figure returns a plain figure dict with numpy float32 trace values."""
    sweeps = [_make_sweep(label="a"), _make_sweep(label="b")]
    fig = build_figure(
        sweeps, _all_flags_true(), "Current Clamp", stored_traces=sweeps[:1]
    )
    assert isinstance(fig, dict)
    assert set(fig) == {"data", "layout"}
    assert fig["data"]
    for trace in fig["data"]:
        assert trace["type"] == "scattergl"
        assert isinstance(trace["y"], np.ndarray)
        assert trace["y"].dtype == np.float32


def test_row_axes_match_make_subplots() -> None:
    """Each row's axis pair is the one make_subplots assigns to that row."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True)
    for row in (1, 2, 3):
        fig.add_trace(go.Scattergl(y=[0.0]), row=row, col=1)
    for row, trace in zip((1, 2, 3), fig.data, strict=True):
        assert (trace.xaxis, trace.yaxis) == _ROW_AXES[row]


def test_build_figure_layout_is_not_shared_between_calls() -> None:
    """Changing one figure's layout leaves the next figure's layout unchanged."""
    first = build_figure([_make_sweep()], _all_flags_true(), "Current Clamp")
    first["layout"]["yaxis"]["title"]["text"] = "changed"
    first["layout"]["legend"]["x"] = 0.0
    second = build_figure([_make_sweep()], _all_flags_true(), "Current Clamp")
    assert second["layout"]["yaxis"]["title"]["text"] == "Voltage (mV)"
    assert second["layout"]["legend"]["x"] == pytest.approx(0.99)


def test_build_figure_cc_has_three_subplots() -> None:
    """Current Clamp figure has exactly 3 subplots (rows)."""
    sweep = _make_sweep(mode="Current Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    # Each subplot contributes a distinct y-axis entry (yaxis, yaxis2, yaxis3).
    yaxes = [k for k in fig.layout.to_plotly_json() if k.startswith("yaxis")]
    assert len(yaxes) == 3


def test_build_figure_vc_has_three_subplots() -> None:
    """Voltage Clamp figure has exactly 3 subplots."""
    sweep = _make_sweep(mode="Voltage Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    yaxes = [k for k in fig.layout.to_plotly_json() if k.startswith("yaxis")]
    assert len(yaxes) == 3


def test_build_figure_empty_sweeps_has_no_traces() -> None:
    """build_figure with no sweeps gives a figure with no traces that Plotly accepts."""
    fig = _figure([], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    assert len(fig.data) == 0
    assert fig.layout.yaxis3.title.text == "Current (µA/cm²)"


def test_build_figure_vc_skips_classic_columns_absent_from_simulation() -> None:
    """build_figure must not crash when a preset omits IK / INaL / IKL columns.

    Cortical Pyramidal and STN drop the HH-style core ``"K"`` channel since
    #320, so their voltage-clamp results have no ``IK`` / ``IKL`` / ``INaL``
    columns and no ``n`` gate.  The ``Sweep.from_result`` classifier then
    leaves the corresponding classic attributes (``potassium_current``,
    ``k_leak_current``, ``na_leak_current``, ``potassium_activation``) as
    empty lists.  Default ``TraceVisibility`` has all five flags set to True,
    so the figure must build every trace the sweep actually has and skip the
    rest.  Two sweeps exercise the multi-sweep path, as the Na+ Channel
    Activation protocol on Cortical Pyramidal does in voltage clamp.
    """
    n = _N
    t = np.linspace(0.0, 50.0, n)
    # Build a result that mirrors what Cortical Pyramidal produces in VC:
    # INa is present, IK/INaL/IKL/n are not.
    fields = [
        ("time", np.float64),
        ("voltage", np.float64),
        ("Itotal", np.float64),
        ("INa", np.float64),
        ("m", np.float64),
        ("h", np.float64),
    ]
    result = np.empty(n, dtype=np.dtype(fields))
    result["time"] = t
    result["voltage"] = np.full(n, -65.0)
    result["Itotal"] = np.zeros(n)
    result["INa"] = np.zeros(n)
    result["m"] = np.full(n, 0.05)
    result["h"] = np.full(n, 0.6)
    # Two sweeps so build_figure takes the multi-sweep path.
    sweep1 = Sweep.from_result(
        result, _make_stimulus(n), "s1", "#888888", "Voltage Clamp"
    )
    sweep2 = Sweep.from_result(
        result, _make_stimulus(n), "s2", "#999999", "Voltage Clamp"
    )

    fig = _figure(
        [sweep1, sweep2], visibility=_all_flags_true(), clamp_mode="Voltage Clamp"
    )
    # Per sweep: total current, I_Na, m, h and the command.
    names = [trace.name for trace in fig.data]
    assert names[:5] == ["I_total", "I_Na", "m", "h", "Command (mV)"]
    assert len(names) == 10


# ---------------------------------------------------------------------------
# build_figure — single-sweep trace counts
# ---------------------------------------------------------------------------


def test_build_figure_cc_single_sweep_trace_count() -> None:
    """Current Clamp single sweep: voltage + 3 gating + stimulus = 5 traces."""
    sweep = _make_sweep(mode="Current Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    # voltage(1) + n, m, h(3) + stimulus(1) = 5
    assert len(fig.data) == 5


def test_build_figure_vc_single_sweep_trace_count() -> None:
    """Voltage Clamp single sweep: 5 current traces + 3 gating + stimulus = 9."""
    sweep = _make_sweep(mode="Voltage Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    # total, Na, K, NaL, KL(5) + n, m, h(3) + stimulus(1) = 9
    assert len(fig.data) == 9


# ---------------------------------------------------------------------------
# build_figure — CC voltage and stimulus/command trace colors
# ---------------------------------------------------------------------------


def test_build_figure_cc_voltage_uses_fixed_color() -> None:
    """Current Clamp voltage trace uses CC_VOLTAGE_COLOR, not the sweep color."""
    sweep = _make_sweep(label="", color="#ff0000", mode="Current Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    voltage_traces = [t for t in fig.data if "Voltage" in (t.name or "")]
    assert len(voltage_traces) == 1, "Expected exactly one voltage trace"
    assert voltage_traces[0].line.color == CC_VOLTAGE_COLOR, (
        f"CC voltage should use CC_VOLTAGE_COLOR ({CC_VOLTAGE_COLOR!r}), "
        f"got {voltage_traces[0].line.color!r}"
    )


def test_build_figure_cc_stimulus_uses_stimulus_color() -> None:
    """Current Clamp stimulus trace uses STIMULUS_COLOR."""
    sweep = _make_sweep(label="", color="#ff0000", mode="Current Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    stim_traces = [t for t in fig.data if "Stimulus" in (t.name or "")]
    assert len(stim_traces) == 1, "Expected exactly one stimulus trace"
    assert stim_traces[0].line.color == STIMULUS_COLOR, (
        f"CC stimulus should use STIMULUS_COLOR ({STIMULUS_COLOR!r}), "
        f"got {stim_traces[0].line.color!r}"
    )


def test_build_figure_vc_command_uses_stimulus_color() -> None:
    """Voltage Clamp command trace uses STIMULUS_COLOR, matching CC stimulus."""
    sweep = _make_sweep(label="", color="#ff0000", mode="Voltage Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    cmd_traces = [t for t in fig.data if "Command" in (t.name or "")]
    assert len(cmd_traces) == 1, "Expected exactly one Command trace"
    assert cmd_traces[0].line.color == STIMULUS_COLOR, (
        f"VC command should use STIMULUS_COLOR ({STIMULUS_COLOR!r}), "
        f"got {cmd_traces[0].line.color!r}"
    )


# ---------------------------------------------------------------------------
# build_figure — hovermode
# ---------------------------------------------------------------------------


def test_build_figure_single_sweep_hovermode_x_unified() -> None:
    """Single-sweep mode uses hovermode='x unified'."""
    sweep = _make_sweep()
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    assert fig.layout.hovermode == "x unified"


def test_build_figure_multi_sweep_hovermode_x() -> None:
    """Multi-sweep mode uses hovermode='x'."""
    sweeps = [_make_sweep(label=f"{v} mV") for v in [-60, -40, -20]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    assert fig.layout.hovermode == "x"


def test_build_figure_show_hover_false_disables_hovermode() -> None:
    """When show_hover is False the figure hovermode is set to False."""
    sweep = _make_sweep()
    fig = _figure(
        [sweep],
        visibility=_all_flags_true(),
        clamp_mode="Current Clamp",
        show_hover=False,
    )
    assert fig.layout.hovermode is False


def test_build_figure_show_hover_false_multi_sweep() -> None:
    """When show_hover is False multi-sweep figures also disable hovermode."""
    sweeps = [_make_sweep(label=f"{v} mV") for v in [-60, -40, -20]]
    fig = _figure(
        sweeps,
        visibility=_all_flags_true(),
        clamp_mode="Voltage Clamp",
        show_hover=False,
    )
    assert fig.layout.hovermode is False


# ---------------------------------------------------------------------------
# build_figure — multi-sweep hover readout metadata
# ---------------------------------------------------------------------------


def test_build_figure_multi_sweep_adds_no_extra_traces() -> None:
    """Multi-sweep figures contain only the sweeps' own traces."""
    sweeps = [_make_sweep(label=f"{v} mV") for v in [-60, -40, -20]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Current Clamp")
    # Current Clamp: voltage + 3 gating + stimulus per sweep.
    assert len(fig.data) == 5 * len(sweeps)
    assert all(t.meta["sweep"] >= 0 for t in fig.data)


def test_build_figure_multi_sweep_data_traces_hoverinfo_skip() -> None:
    """In multi-sweep mode every trace skips Plotly hover, so no tooltip box shows."""
    sweeps = [_make_sweep(label=f"{v} mV") for v in [-60, -40]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Current Clamp")
    for trace in fig.data:
        assert trace.hoverinfo == "skip", (
            f"Expected hoverinfo='skip' on trace '{trace.name}'"
        )


def test_build_figure_multi_sweep_cc_readout_meta() -> None:
    """Current Clamp multi-sweep traces carry sweep label, column and decimals."""
    sweeps = [_make_sweep(label=f"{v} pA") for v in [-80, 120]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Current Clamp")
    by_sweep: dict[int, list[tuple[str, str, int]]] = {}
    for t in fig.data:
        m = t.meta
        by_sweep.setdefault(m["sweep"], []).append(
            (m["label"], m["column"], m["decimals"])
        )
    assert by_sweep[0] == [
        ("-80 pA", "V (mV)", 2),
        ("-80 pA", "n", 3),
        ("-80 pA", "m", 3),
        ("-80 pA", "h", 3),
        ("-80 pA", "Stim", 2),
    ]
    assert [col for _, col, _ in by_sweep[1]] == [col for _, col, _ in by_sweep[0]]
    assert {label for label, _, _ in by_sweep[1]} == {"120 pA"}


def test_build_figure_multi_sweep_vc_readout_columns() -> None:
    """Voltage Clamp readout columns use the registry current labels."""
    sweeps = [_make_sweep(label=f"{v} mV", mode="Voltage Clamp") for v in [-60, 0]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    columns = [t.meta["column"] for t in fig.data if t.meta["sweep"] == 0]
    assert columns[0] == "I_total"
    assert "I_Na" in columns
    assert "I_K" in columns
    assert columns[-1] == "Cmd (mV)"
    decimals = {t.meta["column"]: t.meta["decimals"] for t in fig.data}
    assert decimals["I_total"] == 2
    assert decimals["h"] == 3
    assert decimals["Cmd (mV)"] == 2


def test_build_figure_single_sweep_has_no_readout_meta() -> None:
    """Single-sweep traces keep the Plotly tooltip and carry no readout metadata."""
    fig = _figure(
        [_make_sweep()], visibility=_all_flags_true(), clamp_mode="Current Clamp"
    )
    for t in fig.data:
        assert t.meta == {"sweep": 0}
        assert t.hoverinfo is None


def test_build_figure_stored_traces_have_no_readout_meta() -> None:
    """Stored reference traces are left out of the multi-sweep readout."""
    sweeps = [_make_sweep(label=f"s{i}") for i in range(2)]
    stored = [_make_sweep(label="Ref")]
    fig = _figure(sweeps, _all_flags_true(), "Current Clamp", stored_traces=stored)
    stored_traces = [t for t in fig.data if t.meta["sweep"] == -1]
    assert len(stored_traces) == 2  # voltage + stimulus
    for t in stored_traces:
        assert "column" not in t.meta


def test_compute_trace_visibility_map_multi_sweep_indices_match_figure() -> None:
    """Visibility-map indices point at the matching traces of a multi-sweep figure."""
    sweeps = [_make_sweep(label=f"s{i}", mode="Voltage Clamp") for i in range(3)]
    stored = [_make_sweep(label="Ref", mode="Voltage Clamp")]
    fig = _figure(sweeps, _all_flags_true(), "Voltage Clamp", stored_traces=stored)
    result = compute_trace_visibility_map(
        sweeps,
        "Voltage Clamp",
        additional_gating_field_map={"h": "show_h"},
        stored_traces=stored,
    )
    assert [fig.data[i].meta["column"] for i in result["show_total_current"]] == [
        "I_total"
    ] * 3
    assert [fig.data[i].meta["column"] for i in result["show_h"]] == ["h"] * 3


# ---------------------------------------------------------------------------
# build_figure — visibility flags
# ---------------------------------------------------------------------------


def test_build_figure_hidden_voltage_trace_is_present_but_not_visible() -> None:
    """Voltage trace is in fig.data but has visible=False when toggled off."""
    sweep = _make_sweep(mode="Current Clamp")
    vis = TraceVisibility(voltage=False)
    fig = _figure([sweep], visibility=vis, clamp_mode="Current Clamp")
    voltage_traces = [t for t in fig.data if "Voltage" in (t.name or "")]
    assert len(voltage_traces) == 1
    assert voltage_traces[0].visible is False


def test_build_figure_hidden_trace_does_not_remove_it() -> None:
    """Disabling a flag sets visible=False; it never removes the trace."""
    sweep = _make_sweep(mode="Current Clamp")
    vis_on = TraceVisibility()
    vis_off = TraceVisibility(voltage=False)
    fig_on = _figure([sweep], visibility=vis_on, clamp_mode="Current Clamp")
    fig_off = _figure([sweep], visibility=vis_off, clamp_mode="Current Clamp")
    assert len(fig_on.data) == len(fig_off.data)


def test_build_figure_gating_traces_hidden_when_flags_off() -> None:
    """All gating traces are present but hidden when their flags are False."""
    # Use an empty label so trace names are plain "n", "m", "h".
    sweep = _make_sweep(label="", mode="Current Clamp")
    vis = TraceVisibility(channel_gating={"n": False, "m": False, "h": False})
    fig = _figure([sweep], visibility=vis, clamp_mode="Current Clamp")
    gating_traces = [t for t in fig.data if t.name in ("n", "m", "h")]
    assert len(gating_traces) == 3
    assert all(tr.visible is False for tr in gating_traces)


# ---------------------------------------------------------------------------
# build_figure — saved sweeps
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# compute_trace_visibility_map
# ---------------------------------------------------------------------------


def test_compute_trace_visibility_map_cc_single_sweep_gating_fields() -> None:
    """CC single sweep maps the registry's per-channel show_*_gating fields."""
    from neuroclamp_ui.channels import GATING_FIELD_MAP

    sweep = _make_sweep(mode="Current Clamp")
    result = compute_trace_visibility_map(
        [sweep],
        "Current Clamp",
        additional_gating_field_map=GATING_FIELD_MAP,
    )
    # trace order: voltage(0), n(1), m(2), h(3), stimulus(4, not mapped).
    # n routes to show_k_gating; m and h route to show_na_gating.
    assert result["show_voltage"] == [0]
    assert result["show_k_gating"] == [1]
    assert result["show_na_gating"] == [2, 3]
    assert "show_nal_current" not in result
    assert "show_kl_current" not in result


def test_compute_trace_visibility_map_vc_single_sweep_classic_fields() -> None:
    """VC single sweep maps the registry-derived show_* fields to indices."""
    from neuroclamp_ui.channels import CURRENT_FIELD_MAP, GATING_FIELD_MAP

    sweep = _make_sweep(mode="Voltage Clamp")
    result = compute_trace_visibility_map(
        [sweep],
        "Voltage Clamp",
        additional_current_field_map=CURRENT_FIELD_MAP,
        additional_gating_field_map=GATING_FIELD_MAP,
    )
    # trace order: total(0), INa(1), IK(2), INaL(3), IKL(4), n(5), m(6), h(7), stim(8)
    assert result["show_total_current"] == [0]
    assert result["show_na_current"] == [1]
    assert result["show_k_current"] == [2]
    assert result["show_nal_current"] == [3]
    assert result["show_kl_current"] == [4]
    assert result["show_k_gating"] == [5]
    assert result["show_na_gating"] == [6, 7]
    assert "show_voltage" not in result


def test_compute_trace_visibility_map_cc_multi_sweep_accumulates_indices() -> None:
    """Multi-sweep CC maps each field to one index per sweep."""
    from neuroclamp_ui.channels import GATING_FIELD_MAP

    sweeps = [_make_sweep(mode="Current Clamp"), _make_sweep(mode="Current Clamp")]
    result = compute_trace_visibility_map(
        sweeps, "Current Clamp", additional_gating_field_map=GATING_FIELD_MAP
    )
    # Sweep 0: voltage(0), n(1), m(2), h(3), stim(4)
    # Sweep 1: voltage(5), n(6), m(7), h(8), stim(9)
    assert result["show_voltage"] == [0, 5]
    assert result["show_k_gating"] == [1, 6]
    assert result["show_na_gating"] == [2, 3, 7, 8]


def test_compute_trace_visibility_map_cc_additional_gating_mapped() -> None:
    """CC sweep with auxiliary gating maps the field to the correct index."""
    extra = {"r": [0.0] * _N}
    sweep = _make_sweep(mode="Current Clamp", extra_cols=extra)
    gating_map = {"r": "show_ih_gating", "n": "show_k_gating", "h": "show_na_gating"}
    result = compute_trace_visibility_map(
        [sweep], "Current Clamp", additional_gating_field_map=gating_map
    )
    # voltage(0), n(1), m(2 — unmapped, _skip), h(3), r(4), stim(5)
    assert result["show_ih_gating"] == [4]
    assert result["show_na_gating"] == [3]
    assert result["show_k_gating"] == [1]


def test_compute_trace_visibility_map_vc_additional_current_mapped() -> None:
    """VC sweep with auxiliary current maps the field to the correct index."""
    from neuroclamp_ui.channels import GATING_FIELD_MAP

    extra = {"IFoo": [0.0] * _N}
    sweep = _make_sweep(mode="Voltage Clamp", extra_cols=extra)
    curr_map = {"IFoo": "show_foo_current"}
    result = compute_trace_visibility_map(
        [sweep],
        "Voltage Clamp",
        additional_current_field_map=curr_map,
        additional_gating_field_map=GATING_FIELD_MAP,
    )
    # total(0), Na(1, _skip), K(_skip 2), NaL(_skip 3), KL(_skip 4), IFoo(5),
    # n(6 → show_k_gating), m(7 → show_na_gating), h(8 → show_na_gating).
    assert result["show_foo_current"] == [5]
    assert result["show_k_gating"] == [6]
    assert result["show_na_gating"] == [7, 8]


def test_compute_trace_visibility_map_multi_gating_keys_same_field() -> None:
    """Two gating keys sharing one field name both map to that field."""
    extra = {"a": [0.0] * _N, "b": [0.0] * _N}
    sweep = _make_sweep(mode="Current Clamp", extra_cols=extra)
    gating_map = {"a": "show_ika_gating", "b": "show_ika_gating"}
    result = compute_trace_visibility_map(
        [sweep], "Current Clamp", additional_gating_field_map=gating_map
    )
    # voltage(0), n(_skip 1), m(_skip 2), h(_skip 3), a(4), b(5), stim(_skip 6)
    assert result["show_ika_gating"] == [4, 5]


def test_compute_trace_visibility_map_unknown_additional_key_advances_counter() -> None:
    """Additional keys absent from the field map still advance the index counter."""
    from neuroclamp_ui.channels import GATING_FIELD_MAP

    extra = {"IUnknown": [0.0] * _N}
    sweep = _make_sweep(mode="Voltage Clamp", extra_cols=extra)
    result = compute_trace_visibility_map(
        [sweep], "Voltage Clamp", additional_gating_field_map=GATING_FIELD_MAP
    )
    # total(_skip 0), Na(_skip 1), K(_skip 2), NaL(_skip 3), KL(_skip 4),
    # IUnknown(_skip 5), n(6 → show_k_gating), m(7 → show_na_gating), h(8).
    assert result["show_k_gating"] == [6]
    assert result["show_na_gating"] == [7, 8]


# ---------------------------------------------------------------------------
# build_figure with stored_traces
# ---------------------------------------------------------------------------


def test_build_figure_stored_traces_come_last_and_dashed() -> None:
    """A figure with stored traces ends with their dashed response and stimulus."""
    sweep = _make_sweep(mode="Current Clamp")
    stored = _make_sweep(mode="Current Clamp")
    stored = stored.model_copy(update={"label": "Stored 1"})
    fig = _figure([sweep], TraceVisibility(), "Current Clamp", stored_traces=[stored])
    response, stimulus = fig.data[-2:]
    assert (response.name, stimulus.name) == ("Stored 1", "Stored 1")
    assert (response.line.dash, stimulus.line.dash) == ("dash", "dash")
    assert (response.yaxis, stimulus.yaxis) == ("y", "y3")


def test_build_figure_stored_traces_adds_extra_traces() -> None:
    """build_figure with stored traces produces more traces than without."""
    sweep = _make_sweep(mode="Current Clamp")
    stored = _make_sweep(mode="Current Clamp")

    fig_no_stored = _figure([sweep], TraceVisibility(), "Current Clamp")
    fig_with_stored = _figure(
        [sweep], TraceVisibility(), "Current Clamp", stored_traces=[stored]
    )

    assert len(fig_with_stored.data) > len(fig_no_stored.data)


def test_compute_trace_visibility_map_with_stored_traces_advances_counter() -> None:
    """Stored traces advance trace index counter without polluting the result map."""
    sweep = _make_sweep(mode="Current Clamp")
    stored = _make_sweep(mode="Current Clamp")

    result_without = compute_trace_visibility_map([sweep], "Current Clamp")
    result_with = compute_trace_visibility_map(
        [sweep], "Current Clamp", stored_traces=[stored]
    )

    # The recorded show_* indices must be identical regardless of stored traces.
    assert result_without == result_with


# ---------------------------------------------------------------------------
# build_figure — legend visibility
# ---------------------------------------------------------------------------


def test_build_figure_cc_single_sweep_stimulus_not_in_legend() -> None:
    """Current Clamp single sweep: stimulus trace is excluded from the legend."""
    sweep = _make_sweep(mode="Current Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    stim_traces = [t for t in fig.data if "Stimulus" in (t.name or "")]
    assert all(t.showlegend is False for t in stim_traces), (
        "Stimulus traces must not appear in the legend"
    )


def test_build_figure_vc_single_sweep_command_not_in_legend() -> None:
    """Voltage Clamp single sweep: command trace is excluded from the legend."""
    sweep = _make_sweep(mode="Voltage Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    cmd_traces = [t for t in fig.data if "Command" in (t.name or "")]
    assert all(t.showlegend is False for t in cmd_traces), (
        "Command traces must not appear in the legend"
    )


def test_build_figure_cc_single_sweep_only_gating_in_legend() -> None:
    """Current Clamp single sweep: voltage is suppressed (sole trace); gating shown."""
    sweep = _make_sweep(label="", mode="Current Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Current Clamp")
    legend_names = {t.name for t in fig.data if t.showlegend is not False}
    # Row 1 has only Voltage — suppressed because sole entry.
    assert "Voltage (mV)" not in legend_names
    # Gating row has 3 entries so all three are shown.
    assert "n" in legend_names
    assert "m" in legend_names
    assert "h" in legend_names


def test_build_figure_vc_single_sweep_currents_and_gating_in_legend() -> None:
    """Voltage Clamp single sweep: current and gating traces appear in the legend."""
    sweep = _make_sweep(label="", mode="Voltage Clamp")
    fig = _figure([sweep], visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    legend_traces = [t for t in fig.data if t.showlegend is not False]
    names = {t.name for t in legend_traces}
    assert "I_total" in names
    assert "I_Na" in names
    assert "I_K" in names
    assert "I_NaL" in names
    assert "I_KL" in names
    assert "n" in names
    assert "m" in names
    assert "h" in names


def test_build_figure_multi_sweep_only_first_sweep_in_legend() -> None:
    """Multi-sweep mode: only the first sweep's traces appear in the legend."""
    sweeps = [_make_sweep(label=f"{v} mV", mode="Voltage Clamp") for v in [-60, -40]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    legend_names = {t.name for t in fig.data if t.showlegend is not False}
    # Traces from the second sweep must not appear.
    assert not any(n.startswith("-40 mV ") for n in legend_names), (
        "Second sweep traces must not appear in the legend"
    )


def test_build_figure_multi_sweep_legend_names_have_no_voltage_prefix() -> None:
    """Multi-sweep legends use bare names — no command level on currents or gating."""
    sweeps = [_make_sweep(label=f"{v} mV", mode="Voltage Clamp") for v in [-60, -40]]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Voltage Clamp")
    legend_names = {t.name for t in fig.data if t.showlegend is not False}
    # Current traces must use bare channel labels, not "-60 mV I_total" etc.
    assert "I_total" in legend_names
    assert "I_Na" in legend_names
    assert "I_K" in legend_names
    assert "I_NaL" in legend_names
    assert "I_KL" in legend_names
    # Gating traces must use bare variable names, not "-60 mV n" etc.
    assert "n" in legend_names
    assert "m" in legend_names
    assert "h" in legend_names
    assert not any("mV" in n for n in legend_names)


def test_build_figure_cc_multi_sweep_gating_names_bare() -> None:
    """CC multi-sweep: all gating traces use bare names regardless of sweep index.

    Selecting a non-first sweep triggers the JS legend to show that sweep's
    gating traces.  Those traces must not carry a stimulus-amplitude prefix
    (e.g. "+5.0 uA/cm^2 n") so the legend always reads "n", "m", "h".
    """
    sweeps = [
        _make_sweep(label=f"{c:+.1f} uA/cm^2", mode="Current Clamp") for c in [0.0, 5.0]
    ]
    fig = _figure(sweeps, visibility=_all_flags_true(), clamp_mode="Current Clamp")
    gating_traces = [t for t in fig.data if getattr(t, "legend", None) == "legend2"]
    assert gating_traces, "Expected gating traces with legend='legend2'"
    for trace in gating_traces:
        assert "uA" not in trace.name, (
            f"Gating trace name '{trace.name}' must not contain stimulus prefix"
        )


def test_build_figure_stored_trace_stimulus_not_in_legend() -> None:
    """Stored trace stimulus traces are excluded from the legend."""
    sweep = _make_sweep(mode="Current Clamp")
    stored = _make_sweep(mode="Current Clamp")
    stored = stored.model_copy(update={"label": "Ref"})
    fig = _figure([sweep], TraceVisibility(), "Current Clamp", stored_traces=[stored])
    # Stored traces add two traces named "Ref": one on row 1, one on stimulus row.
    ref_traces = [t for t in fig.data if t.name == "Ref"]
    assert len(ref_traces) == 2  # noqa: PLR2004
    stimulus_ref = [t for t in ref_traces if t.showlegend is False]
    assert len(stimulus_ref) == 1, "Stored trace stimulus must be excluded from legend"


# ---------------------------------------------------------------------------
# Sweep metadata (meta.sweep) embedding
# ---------------------------------------------------------------------------


def test_sweep_meta_vc_multi_sweep() -> None:
    """Multi-sweep VC figure embeds correct sweep index in trace meta."""
    sweeps = [
        _make_sweep(label=f"{v} mV", mode="Voltage Clamp") for v in [-60, -40, -20]
    ]
    fig = _figure(sweeps, TraceVisibility(), "Voltage Clamp")
    for trace in fig.data:
        assert trace.meta is not None, "Every trace must have meta"
        assert "sweep" in trace.meta, "Every trace meta must contain 'sweep' key"
    # Every sweep index 0..n-1 must be represented, with the same trace count each.
    counts = Counter(t.meta["sweep"] for t in fig.data if t.meta["sweep"] >= 0)
    assert sorted(counts.keys()) == list(range(len(sweeps))), (
        "Sweep indices should span 0..n-1"
    )
    assert len(set(counts.values())) == 1, (
        f"All sweeps should have equal trace counts; got {counts}"
    )


def test_sweep_meta_cc_multi_sweep() -> None:
    """Multi-sweep CC figure embeds correct sweep index in trace meta."""
    sweeps = [_make_sweep(label=f"s{i}", mode="Current Clamp") for i in range(2)]
    fig = _figure(sweeps, TraceVisibility(), "Current Clamp")
    counts = Counter(t.meta["sweep"] for t in fig.data if t.meta["sweep"] >= 0)
    assert sorted(counts.keys()) == list(range(len(sweeps))), (
        "Sweep indices should span 0..n-1"
    )
    assert len(set(counts.values())) == 1, (
        f"All sweeps should have equal trace counts; got {counts}"
    )


def test_sweep_meta_negative_for_stored_traces() -> None:
    """Stored traces have meta.sweep == -1."""
    current = [_make_sweep(mode="Current Clamp")]
    stored = [_make_sweep(mode="Current Clamp")]
    stored[0] = stored[0].model_copy(update={"label": "Ref"})
    fig = _figure(current, TraceVisibility(), "Current Clamp", stored_traces=stored)
    # Current sweep traces use sweep=0; stored traces must all use -1.
    non_current = [t for t in fig.data if t.meta["sweep"] != 0]
    assert len(non_current) > 0, "Expected stored traces to be present"
    for t in non_current:
        assert t.meta["sweep"] == -1


def test_sweep_meta_with_additional_channels() -> None:
    """Additional current/gating traces carry the correct sweep index."""
    extra = {"ih_current": [0.5] * _N}
    sweeps = [
        _make_sweep(label="s0", mode="Voltage Clamp", extra_cols=extra),
        _make_sweep(label="s1", mode="Voltage Clamp", extra_cols=extra),
    ]
    fig = _figure(sweeps, TraceVisibility(), "Voltage Clamp")
    counts = Counter(t.meta["sweep"] for t in fig.data if t.meta["sweep"] >= 0)
    assert sorted(counts.keys()) == list(range(len(sweeps))), (
        "Sweep indices should span 0..n-1"
    )
    assert len(set(counts.values())) == 1, (
        f"All sweeps should have equal trace counts; got {counts}"
    )


def test_sweep_traces_have_correct_yaxis_assignments() -> None:
    """Sweep traces are assigned to the correct subplot yaxis.

    The client-side sweep-highlight JS uses gd.data[i].yaxis to group traces
    by subplot row when resolving which sweep the user clicked.  This test
    verifies the contract: response traces use 'y', gating traces use 'y2',
    and stimulus traces use 'y3'.
    """
    sweeps = [
        _make_sweep(label=f"{v} mV", mode="Voltage Clamp") for v in [-60, -40, -20]
    ]
    fig = _figure(sweeps, TraceVisibility(), "Voltage Clamp")

    # Filter by meta.sweep >= 0 to exclude stored traces.
    sweep_traces = [t for t in fig.data if t.meta and t.meta.get("sweep", -1) >= 0]

    yaxis_values = {t.yaxis for t in sweep_traces}
    assert "y" in yaxis_values, "Response traces must use yaxis='y'"
    assert "y2" in yaxis_values, "Gating traces must use yaxis='y2'"
    assert "y3" in yaxis_values, "Stimulus traces must use yaxis='y3'"

    # Every sweep trace must have a non-None yaxis.
    for i, t in enumerate(sweep_traces):
        assert t.yaxis is not None, f"Trace {i} must have a yaxis assignment"


# ---------------------------------------------------------------------------
# Sweep.dvdt field
# ---------------------------------------------------------------------------


def test_sweep_dvdt_populated_by_from_result() -> None:
    """Sweep.from_result populates the dvdt field with a non-empty trace."""
    result = _make_result()
    stim = _make_stimulus()
    s = Sweep.from_result(result, stim, "A", "#fff", "Current Clamp")
    assert len(s.dvdt) == _N, "dvdt must have the same length as the time axis"


def test_sweep_dvdt_empty_when_voltage_absent() -> None:
    """The dvdt field is empty when the result has no voltage column."""
    base = _make_result()
    assert base.dtype.names is not None
    names = [f for f in base.dtype.names if f != "voltage"]
    result = np.empty(len(base), dtype=np.dtype([(n, np.float64) for n in names]))
    for n in names:
        result[n] = base[n]
    s = Sweep.from_result(result, _make_stimulus(), "", "", "Current Clamp")
    assert s.dvdt.size == 0


# ---------------------------------------------------------------------------
# build_hyperpolarization_figure
# ---------------------------------------------------------------------------


def _hyp_data(sag_ratios: list[float | None]) -> dict[str, Any]:
    """Return serialized sag and rebound results for two steps.

    Args:
        sag_ratios: The sag ratio of each step.

    Returns:
        The dict the figure builder takes.
    """
    return {
        "current_steps": [-4.0, -2.0],
        "sag_amplitudes": [12.3, 4.5],
        "sag_ratios": sag_ratios,
        "rebound_spike_counts": [2, 0],
    }


def test_build_hyperpolarization_figure_plots_ratio_and_hovers_amplitude():
    """The ratio is on the left axis, and both traces' hovers give the mV."""
    fig = build_hyperpolarization_figure(_hyp_data([0.31, 0.22]))
    sag, rebound = fig.data
    assert list(sag.y) == [0.31, 0.22]
    assert fig.layout.yaxis.title.text == "Sag ratio"
    assert list(rebound.y) == [2, 0]
    for trace in (sag, rebound):
        assert "Sag ratio: 0.31" in trace.hovertext[0]
        assert "12.3 mV" in trace.hovertext[0]
    assert not fig.layout.annotations


def test_build_hyperpolarization_figure_leaves_a_gap_without_a_ratio():
    """A step with no ratio is a gap, while its amplitude stays on hover."""
    fig = build_hyperpolarization_figure(_hyp_data([None, 0.22]))
    sag, rebound = fig.data
    assert list(sag.y) == [None, 0.22]
    assert "Sag ratio: —" in rebound.hovertext[0]
    assert "12.3 mV" in rebound.hovertext[0]
    assert not fig.layout.annotations


def test_build_hyperpolarization_figure_keeps_a_passive_residue_flat():
    """Ratios near zero lie on the axis; larger ones, even above 1, fit in it."""
    residue = build_hyperpolarization_figure(_hyp_data([1e-12, 9e-10]))
    assert residue.layout.yaxis.range[1] == pytest.approx(0.1)
    large = build_hyperpolarization_figure(_hyp_data([1.2, 0.3]))
    assert large.layout.yaxis.range[1] > 1.2


def test_build_hyperpolarization_figure_says_when_no_step_has_a_ratio():
    """An empty ratio trace is explained, and its axis has no made-up ticks."""
    fig = build_hyperpolarization_figure(_hyp_data([None, None]))
    assert "No sag ratio" in fig.layout.annotations[0].text
    assert fig.layout.yaxis.showticklabels is False


# ---------------------------------------------------------------------------
# build_tau_v_figure
# ---------------------------------------------------------------------------


def test_build_tau_v_figure_returns_figure_with_two_traces_when_no_double_exp():
    """Without any double-exp fits the figure has activation + inactivation."""
    tau_v_data = {
        "voltages": [-40.0, -20.0, 0.0, 20.0],
        "tau_activation": [1.2, 0.8, 0.5, 0.3],
        "tau_inactivation": [None, 5.0, 4.0, 3.5],
        "tau_inactivation_slow": [None, None, None, None],
        "has_double_exp": [False, False, False, False],
    }
    fig = build_tau_v_figure(tau_v_data)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    trace_names = {trace.name for trace in fig.data}
    assert "τ activation" in trace_names
    assert "τ inactivation" in trace_names


def test_build_tau_v_figure_includes_slow_trace_when_any_double_exp_accepted():
    """When at least one step has double-exp, a third (slow) trace appears."""
    tau_v_data = {
        "voltages": [-40.0, -20.0, 0.0],
        "tau_activation": [1.2, 0.8, 0.5],
        "tau_inactivation": [3.0, 2.5, 2.0],
        "tau_inactivation_slow": [None, 25.0, None],
        "has_double_exp": [False, True, False],
    }
    fig = build_tau_v_figure(tau_v_data)
    assert len(fig.data) == 3
    trace_names = {trace.name for trace in fig.data}
    assert "τ inactivation (slow)" in trace_names


def test_build_tau_v_figure_uses_log_y_axis_and_voltage_x_axis():
    """The τ-V figure uses a log y-axis and a Voltage (mV) x-axis."""
    tau_v_data = {
        "voltages": [-40.0, -20.0],
        "tau_activation": [1.0, 0.5],
        "tau_inactivation": [4.0, 3.0],
        "tau_inactivation_slow": [None, None],
        "has_double_exp": [False, False],
    }
    fig = build_tau_v_figure(tau_v_data)
    assert fig.layout.yaxis.type == "log"
    assert "Voltage" in str(fig.layout.xaxis.title.text)
    assert "τ" in str(fig.layout.yaxis.title.text)


# ---------------------------------------------------------------------------
# build_inactivation_figure
# ---------------------------------------------------------------------------


def test_build_inactivation_figure_points_only_when_not_converged():
    """Without a converged fit the figure has only the h∞ scatter trace."""
    data = {
        "prepulse_voltages": [-100.0, -60.0, -20.0],
        "h_normalized": [1.0, 0.5, 0.05],
        "boltzmann_converged": False,
        "v_half": 0.0,
        "k": 1.0,
        "fit_voltages": [],
        "fit_h_normalized": [],
    }
    fig = build_inactivation_figure(data)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert "h" in str(fig.data[0].name)
    assert len(fig.layout.annotations) == 0


def test_build_inactivation_figure_includes_fit_trace_and_annotation():
    """A converged fit adds a dashed Boltzmann trace and a V½ / k annotation."""
    data = {
        "prepulse_voltages": [-100.0, -60.0, -20.0],
        "h_normalized": [1.0, 0.5, 0.05],
        "boltzmann_converged": True,
        "v_half": -62.0,
        "k": 7.5,
        "fit_voltages": [-100.0, -60.0, -20.0],
        "fit_h_normalized": [0.99, 0.5, 0.01],
    }
    fig = build_inactivation_figure(data)
    assert len(fig.data) == 2
    trace_names = {trace.name for trace in fig.data}
    assert "Boltzmann fit" in trace_names
    assert len(fig.layout.annotations) == 1
    text = fig.layout.annotations[0].text
    assert "V" in text and "k" in text


def test_build_inactivation_figure_axis_titles():
    """The h∞ figure labels its axes Prepulse voltage (mV) and h∞."""
    data = {
        "prepulse_voltages": [-100.0, -20.0],
        "h_normalized": [1.0, 0.05],
        "boltzmann_converged": False,
        "v_half": 0.0,
        "k": 1.0,
        "fit_voltages": [],
        "fit_h_normalized": [],
    }
    fig = build_inactivation_figure(data)
    assert "Prepulse voltage" in str(fig.layout.xaxis.title.text)
    assert "h" in str(fig.layout.yaxis.title.text)


# ---------------------------------------------------------------------------
# build_figure — payload: uniform time axis and float32 values
# ---------------------------------------------------------------------------


def _expanded_time(trace: go.Scattergl) -> np.ndarray:
    """Return the time samples a trace describes, as plotly.js expands them.

    Args:
        trace: A trace from ``build_figure``.

    Returns:
        ``x0 + i * dx`` for a trace with a uniform time axis, else its ``x``.
    """
    if trace.x is not None:
        return np.asarray(trace.x)
    return trace.x0 + np.arange(len(trace.y)) * trace.dx


def test_time_axis_linspace_becomes_x0_dx() -> None:
    """Evenly spaced time is described by its start and interval."""
    t = np.linspace(2.0, 52.0, 2001)
    axis = _time_axis(t)
    assert set(axis) == {"x0", "dx"}
    assert axis["x0"] == 2.0
    assert axis["dx"] == pytest.approx(0.025)
    expanded = axis["x0"] + np.arange(t.size) * axis["dx"]
    np.testing.assert_allclose(expanded, t, rtol=0, atol=1e-12)


def test_time_axis_long_sweep_stays_uniform() -> None:
    """A long, finely sampled sweep is still recognized as evenly spaced."""
    t = np.linspace(0.0, 3020.0, 120_801)
    axis = _time_axis(t)
    assert set(axis) == {"x0", "dx"}
    assert axis["dx"] == pytest.approx(0.025)


def test_time_axis_uneven_time_falls_back_to_explicit_x() -> None:
    """Time samples that are not evenly spaced are sent as an x array."""
    t = np.array([0.0, 0.1, 0.2, 0.35, 0.4])
    axis = _time_axis(t)
    assert set(axis) == {"x"}
    np.testing.assert_array_equal(axis["x"], t)
    assert axis["x"].dtype == np.float64


@pytest.mark.parametrize(
    "t",
    [
        np.array([]),
        np.array([5.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([3.0, 2.0, 1.0]),
        np.array([0.0, 10.0, np.nan, 30.0, 40.0]),
    ],
    ids=["empty", "single", "constant", "decreasing", "nan-inside"],
)
def test_time_axis_irregular_time_falls_back_to_explicit_x(t: np.ndarray) -> None:
    """Empty, single-sample, constant, decreasing or NaN time keeps an x array.

    Args:
        t: Time samples that are not an increasing, evenly spaced grid.
    """
    assert set(_time_axis(t)) == {"x"}


def test_build_figure_traces_send_no_time_array() -> None:
    """Every trace of simulated sweeps describes time with x0/dx, not x.

    Covers current and voltage clamp, single- and multi-sweep figures, and
    stored reference traces.
    """
    cc = [_make_sweep(label=f"s{i}") for i in range(2)]
    vc = [_make_sweep(label=f"v{i}", mode="Voltage Clamp") for i in range(2)]
    figures = [
        _figure(cc[:1], _all_flags_true(), "Current Clamp"),
        _figure(cc, _all_flags_true(), "Current Clamp", stored_traces=vc[:1]),
        _figure(vc, _all_flags_true(), "Voltage Clamp", stored_traces=cc[:1]),
    ]
    for fig in figures:
        for trace in fig.data:
            assert trace.x is None
            np.testing.assert_allclose(
                _expanded_time(trace), cc[0].time, rtol=0, atol=1e-12
            )


def test_build_figure_uneven_time_keeps_explicit_x() -> None:
    """A sweep with uneven time samples is plotted at its exact sample times."""
    sweep = _make_sweep()
    uneven = np.array(sweep.time)
    uneven[1] += 0.3
    sweep = sweep.model_copy(update={"time": uneven})
    fig = _figure([sweep], _all_flags_true(), "Current Clamp")
    for trace in fig.data:
        np.testing.assert_array_equal(np.asarray(trace.x), uneven)


def test_build_figure_values_are_float32_close_to_sweep_data() -> None:
    """Plotted values are float32 and match the sweep data to float32 precision."""
    sweep = _make_sweep()
    voltage = -65.123456789 + np.sin(np.arange(_N))
    voltage[3] = np.nan
    sweep = sweep.model_copy(update={"voltage": voltage})
    fig = _figure([sweep], _all_flags_true(), "Current Clamp")
    for trace in fig.data:
        assert np.asarray(trace.y).dtype == np.float32
    plotted = np.asarray(fig.data[0].y)
    np.testing.assert_allclose(plotted, voltage, rtol=1e-6, equal_nan=True)
    assert np.isnan(plotted[3])


# ---------------------------------------------------------------------------
# build_stored_traces / response_legend_state — in-browser stored-trace updates
# ---------------------------------------------------------------------------


def _figure_data(fig: go.Figure) -> list[dict]:
    """Return a figure's traces as plain dicts, without uids.

    Args:
        fig: The figure.

    Returns:
        One dict per trace, as ``fig.to_dict()`` gives them.
    """
    data = fig.to_dict()["data"]
    for trace in data:
        trace.pop("uid", None)
    return data


def _apply_legend_state(
    data: list[dict], current: list[Sweep], n_stored: int
) -> list[dict]:
    """Apply response_legend_state to trace dicts, as the browser restyle does.

    Args:
        data: Trace dicts to update in place.
        current: The figure's current sweeps.
        n_stored: Number of stored traces the figure holds.

    Returns:
        The updated trace dicts.
    """
    indices, show = response_legend_state(current, n_stored)
    for i in indices:
        data[i]["showlegend"] = show
    return data


@pytest.mark.parametrize("mode", ["Current Clamp", "Voltage Clamp"])
@pytest.mark.parametrize("n_stored", [1, 2])
def test_adding_stored_traces_matches_a_rebuilt_figure(
    mode: str, n_stored: int
) -> None:
    """Appending stored traces and applying the legend state matches build_figure.

    Args:
        mode: Clamp mode of the current sweep and figure.
        n_stored: Number of stored traces added one at a time.
    """
    current = [_make_sweep(label="cur", mode=mode)]
    stored = [
        _make_sweep(label=f"Ref {i}", color=STORED_TRACE_COLORS[i], mode=mode)
        for i in range(n_stored)
    ]
    data = _figure_data(_figure(current, _all_flags_true(), mode))
    for i, sweep in enumerate(stored):
        added = build_stored_traces([sweep], start=i)
        data += _figure_data(go.Figure(data=added))
        _apply_legend_state(data, current, i + 1)

    expected = _figure(current, _all_flags_true(), mode, stored_traces=stored)
    assert data == _figure_data(expected)


@pytest.mark.parametrize("mode", ["Current Clamp", "Voltage Clamp"])
def test_removing_stored_traces_matches_a_rebuilt_figure(mode: str) -> None:
    """Dropping the meta.sweep < 0 traces and applying the legend state matches.

    Args:
        mode: Clamp mode of the current sweep and figure.
    """
    current = [_make_sweep(label="cur", mode=mode)]
    stored = [_make_sweep(label="Ref", mode=mode), _make_sweep(label="Ref 2")]
    data = _figure_data(_figure(current, _all_flags_true(), mode, stored_traces=stored))
    data = [t for t in data if t["meta"]["sweep"] >= 0]
    _apply_legend_state(data, current, 0)

    assert data == _figure_data(_figure(current, _all_flags_true(), mode))


def test_response_legend_state_shows_lone_voltage_only_with_stored_traces() -> None:
    """A lone Current Clamp Voltage legend entry shows once a trace is stored."""
    current = [_make_sweep()]
    assert response_legend_state(current, 0) == ([0], False)
    assert response_legend_state(current, 1) == ([0], True)


def test_response_legend_state_without_current_sweeps_is_empty() -> None:
    """No current sweeps means no legend entries to restyle."""
    assert response_legend_state([], 3) == ([], False)


def test_build_stored_traces_current_clamp_on_voltage_clamp_figure() -> None:
    """A stored Current Clamp sweep plots voltage on row 1 and stimulus on row 3."""
    sweep = _make_sweep(label="Ref", color="#123456", mode="Current Clamp")
    response, stimulus = build_stored_traces([sweep])
    assert (response["xaxis"], response["yaxis"]) == ("x", "y")
    assert (stimulus["xaxis"], stimulus["yaxis"]) == ("x3", "y3")
    np.testing.assert_allclose(response["y"], sweep.voltage)
    np.testing.assert_allclose(stimulus["y"], sweep.stimulus)
    for trace in (response, stimulus):
        assert trace["line"] == {"color": "#123456", "dash": "dash"}
        assert trace["name"] == "Ref"
        assert trace["hoverinfo"] == "skip"
    assert response["showlegend"] is True
    assert stimulus["showlegend"] is False


def test_build_stored_traces_falls_back_to_color_at_start_offset() -> None:
    """A stored sweep without a color takes the palette color at its position."""
    sweep = _make_sweep(label="", color="")
    response, _ = build_stored_traces([sweep], start=2)
    assert response["line"]["color"] == STORED_TRACE_COLORS[2]
    assert response["name"] == "Stored 3"


# ---------------------------------------------------------------------------
# build_phase_plane_figure
# ---------------------------------------------------------------------------


def test_build_phase_plane_figure_plots_array_sweeps_and_skips_empty() -> None:
    """NumPy traces are plotted, one trace per sweep; empty sweeps are skipped."""
    voltage = np.linspace(-70.0, 30.0, 20)
    dvdt = np.gradient(voltage)
    fig = build_phase_plane_figure(
        {
            "sweeps": [
                {"voltage": voltage, "dvdt": dvdt, "label": "a", "color": "#000"},
                {"voltage": np.empty(0), "dvdt": np.empty(0), "label": "b"},
            ]
        }
    )
    assert len(fig.data) == 1
    np.testing.assert_allclose(fig.data[0].x, voltage, rtol=1e-6)
    np.testing.assert_allclose(fig.data[0].y, dvdt, rtol=1e-6)


def test_build_phase_plane_figure_sends_float32_traces() -> None:
    """Phase-plane traces are serialized as float32 to halve the payload."""
    voltage = np.linspace(-70.0, 30.0, 20)
    fig = build_phase_plane_figure(
        {"sweeps": [{"voltage": voltage, "dvdt": np.gradient(voltage)}]}
    )
    trace = json.loads(pio.to_json(fig))["data"][0]
    assert trace["x"]["dtype"] == "f4"
    assert trace["y"]["dtype"] == "f4"


# ---------------------------------------------------------------------------
# build_fi_figure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slope_fit", "expected"),
    [
        ({"currents": [1.0, 2.0], "rates": [50.0, 100.0]}, True),
        ({}, False),
    ],
)
def test_build_fi_figure_draws_the_slope_fit(slope_fit: dict, expected: bool) -> None:
    """The fitted line joins the rate curves only when the curve has a slope.

    Args:
        slope_fit: The ends of the fitted line, or an empty dict.
        expected: Whether the figure has the line.
    """
    rates = [None, 50.0, 100.0]
    fig = build_fi_figure(
        {
            "current_steps": [0.0, 1.0, 2.0],
            "mean_firing_rates": rates,
            "initial_firing_rates": rates,
            "steady_state_firing_rates": rates,
            "slope_fit": slope_fit,
        }
    )
    lines = {trace.name: trace for trace in fig.data}
    assert {"Mean", "Initial", "Steady-state"} <= set(lines)
    assert ("Slope fit" in lines) is expected
    if expected:
        assert list(lines["Slope fit"].x) == [1.0, 2.0]
        assert list(lines["Slope fit"].y) == [50.0, 100.0]
