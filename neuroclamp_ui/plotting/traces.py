"""Main multi-axis trace figure plus visibility-flag bookkeeping.

Holds :class:`TraceVisibility`, :func:`compute_trace_visibility_map`, and
:func:`build_figure`.  Pure functions — no Reflex dependency.

The figure is built as a plain Plotly figure dict rather than from graph
objects.  Plotly validates every property of a graph object as it is set and
again when the figure is converted to a dict; the traces here are built from
values this module controls, so that validation only costs time.  The layout,
which does not depend on the traces, is still built with ``make_subplots`` and
cached.
"""

import copy
import functools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from plotly.subplots import make_subplots

from neuroclamp_ui.channels import CHANNELS
from neuroclamp_ui.constants import (
    CC_VOLTAGE_COLOR,
    CHANNEL_COLORS,
    CURRENT_CLAMP,
    GATING_VAR_COLORS,
    STIMULUS_COLOR,
    STORED_TRACE_COLORS,
    VOLTAGE_CLAMP,
)
from neuroclamp_ui.sweep import Sweep

# Pre-built ``column_name → "I_<current_key>"`` lookup so traces and the hover
# readout get their display labels from the registry rather than hand-rolled
# string surgery.  Falls back to ``f"I_{column_name}"`` for unknown keys.
_CURRENT_LABELS: dict[str, str] = {ch.column_name: ch.current_label for ch in CHANNELS}

# Decimal places the multi-sweep hover readout uses for each subplot row
# (response, gating, stimulus), keyed by the row numbers ``build_figure``
# places them in.  Gating variables are dimensionless fractions in [0, 1], so
# they get one more digit than the mV / µA/cm² rows.
_READOUT_DECIMALS: dict[int, int] = {1: 2, 2: 3, 3: 2}

# Relative row heights for the 3-row subplot layout (response, gating, stimulus).
_SUBPLOT_ROW_HEIGHTS = [0.5, 0.25, 0.25]

# Vertical gap between subplot rows (fraction of total figure height).
_SUBPLOT_VERT_SPACING = 0.08

# Line width used for the total-current trace in Voltage Clamp mode.
_TOTAL_CURRENT_LINE_WIDTH = 4

# Plot margin in pixels: left, right, top, bottom.
_PLOT_MARGIN = {"l": 60, "r": 20, "t": 30, "b": 40}

# Data type of the plotted values.  float32 keeps about seven significant
# digits, far finer than the plot or the hover readout can show, and halves
# the bytes the browser fetches and decodes.  Export reads the sweeps, not
# the figure, so it keeps full float64 precision.
_DISPLAY_DTYPE = np.float32

# Largest deviation, as a fraction of the sample interval, that a time sample
# may have from an evenly spaced grid for the trace to be sent as ``x0``/``dx``.
# Simulated time comes from ``np.linspace``, whose samples differ from
# ``x0 + i * dx`` by rounding alone.
_UNIFORM_TIME_TOLERANCE = 1e-6


def _time_axis(time: np.ndarray | list[float]) -> dict[str, Any]:
    """Return the Plotly x properties that describe a sweep's time samples.

    Evenly spaced samples are described by their start and interval
    (``x0``/``dx``), which plotly.js expands to ``x0 + i * dx``: the same
    arithmetic ``np.linspace`` uses, so the times agree to within rounding,
    and no time array is sent with each trace.  Samples that are not evenly
    spaced and increasing, or that number fewer than two, are sent as an
    explicit float64 ``x`` array.

    Args:
        time: A sweep's time samples (ms).

    Returns:
        ``{"x0": t0, "dx": dt}`` for evenly spaced samples, otherwise
        ``{"x": time}``.
    """
    t = np.asarray(time, dtype=np.float64)
    n = t.size
    if n < 2:
        return {"x": t}
    dt = (t[-1] - t[0]) / (n - 1)
    if not dt > 0:
        return {"x": t}
    grid = t[0] + np.arange(n) * dt
    # Written so that a NaN sample fails the check.
    if not np.all(np.abs(t - grid) <= _UNIFORM_TIME_TOLERANCE * dt):
        return {"x": t}
    return {"x0": float(t[0]), "dx": float(dt)}


@dataclass
class TraceVisibility:
    """Visibility flags for every plotted trace.

    All bool flags default to ``True`` so callers only need to supply the
    flags they want to override.  Channel-current and channel-gating dicts
    are empty by default, which ``build_figure`` treats as "show all".

    Attributes:
        voltage: Show the membrane voltage trace (Current Clamp).
        total_current: Show the summed ion current trace (Voltage Clamp).
        channel_currents: Visibility flags for per-channel currents, keyed
            by simulation column name (``"INa"``, ``"IK"``, ``"INaL"``,
            ``"IKL"``, ``"Ih"``, ``"IKv31"``, …).
        channel_gating: Visibility flags for per-channel gating variables,
            keyed by gate name (``"n"``, ``"m"``, ``"h"``, ``"sNa12"``,
            ``"r"``, ``"a"``, …).
    """

    voltage: bool = True
    total_current: bool = True
    channel_currents: dict[str, bool] = field(default_factory=dict)
    channel_gating: dict[str, bool] = field(default_factory=dict)


def compute_trace_visibility_map(
    current_sweeps: list[Sweep],
    clamp_mode: str,
    additional_current_field_map: dict[str, str] | None = None,
    additional_gating_field_map: dict[str, str] | None = None,
    stored_traces: list[Sweep] | None = None,
) -> dict[str, list[int]]:
    """Return a mapping from show_* field names to Plotly trace indices.

    Mirrors the trace-insertion order used by ``build_figure`` so callers can
    toggle individual traces via ``Plotly.restyle`` without rebuilding the
    figure.  Only current-sweep traces controlled by a ``show_*`` field are
    mapped; stored traces advance the counter but are not included (they are
    always visible).

    Args:
        current_sweeps: Latest simulation result sweeps.
        clamp_mode: Active UI clamp mode (CURRENT_CLAMP or VOLTAGE_CLAMP).
        additional_current_field_map: Optional mapping from per-channel
            current keys (e.g. ``"INa"``, ``"Ih"``) to ``show_*`` field names
            (e.g. ``"show_na_current"``, ``"show_ih_current"``).  Keys
            absent from the map advance the index counter but are not
            recorded.
        additional_gating_field_map: Optional mapping from gating-variable
            names (e.g. ``"n"``, ``"r"``, ``"sNa12"``) to ``show_*`` field
            names (e.g. ``"show_k_gating"``, ``"show_ih_gating"``).  Keys
            absent from the map advance the index counter but are not
            recorded.
        stored_traces: Oscilloscope-style stored reference traces.  Always
            visible; their indices are not recorded in the result map.

    Returns:
        Dict mapping each ``show_*`` field name to the list of Plotly trace
        indices it controls.  When the same field controls one trace per sweep
        (e.g. multi-sweep Step) the list contains one index per sweep.
    """
    result: dict[str, list[int]] = {}
    idx = 0
    add_curr = additional_current_field_map or {}
    add_gating = additional_gating_field_map or {}

    def _map(field: str) -> None:
        """Record the current index under field and advance the counter."""
        nonlocal idx
        result.setdefault(field, []).append(idx)
        idx += 1

    def _skip() -> None:
        """Advance the trace index counter without recording a mapping."""
        nonlocal idx
        idx += 1

    for sweep in current_sweeps:
        if sweep.clamp_mode == CURRENT_CLAMP:
            _map("show_voltage")
        else:
            # Voltage Clamp: matches _add_vc_currents insertion order — the
            # total current followed by every channel in ``channel_currents``.
            _map("show_total_current")
            for ch_name in sweep.channel_currents:
                field = add_curr.get(ch_name)
                if field:
                    _map(field)
                else:
                    _skip()

        # Gating row is always present in both modes.  Every gate that the
        # active preset's channels produce maps to its joint per-channel
        # ``show_<id>_gating`` toggle via ``GATING_FIELD_MAP``.
        for gv_name in sweep.channel_gating:
            field = add_gating.get(gv_name)
            if field:
                _map(field)
            else:
                _skip()

        _skip()  # stimulus — always visible, no show_* field

    for sweep in stored_traces or []:
        # Stored traces are always visible; just advance the counter.
        if sweep.clamp_mode == CURRENT_CLAMP:
            _skip()  # voltage
        else:
            _skip()  # total_current
        _skip()  # stimulus

    return result


# Axis pair of each subplot row, as ``make_subplots`` names them for the fixed
# 3-row layout.
_ROW_AXES: dict[int, tuple[str, str]] = {
    1: ("x", "y"),
    2: ("x2", "y2"),
    3: ("x3", "y3"),
}


def _trace_dict(
    time_axis: dict[str, Any],
    y: np.ndarray | list[float],
    *,
    name: str,
    row: int,
    line: dict[str, Any],
    visible: bool,
    showlegend: bool,
    legend: str,
    meta: dict[str, Any],
    hoverinfo: str | None = None,
) -> dict[str, Any]:
    """Return one line trace of the figure as a Plotly ``scattergl`` dict.

    Properties that would be empty are left out, as ``go.Figure.to_dict``
    leaves them out: ``line`` when it sets nothing and ``hoverinfo`` when it
    is ``None``.

    Args:
        time_axis: The trace's x properties, from :func:`_time_axis`.
        y: The trace's values; stored as a ``_DISPLAY_DTYPE`` array.
        name: Trace name shown in the legend and hover.
        row: Subplot row number (1-based), which picks the trace's axes.
        line: Line properties (``color``, ``dash``, ``width``).
        visible: Whether the trace is initially visible.
        showlegend: Whether the trace appears in the legend.
        legend: Which Plotly legend object the trace belongs to.
        meta: The trace's ``meta`` (sweep index and hover readout keys).
        hoverinfo: Plotly hoverinfo value (e.g. ``"skip"``); ``None`` uses
            the default.

    Returns:
        The trace dict, with its values as numpy arrays.
    """
    xaxis, yaxis = _ROW_AXES[row]
    trace: dict[str, Any] = {
        "type": "scattergl",
        **time_axis,
        "y": np.asarray(y, dtype=_DISPLAY_DTYPE),
        "name": name,
        "mode": "lines",
        "visible": visible,
        "showlegend": showlegend,
        "legend": legend,
        "meta": meta,
        "xaxis": xaxis,
        "yaxis": yaxis,
    }
    if line:
        trace["line"] = line
    if hoverinfo is not None:
        trace["hoverinfo"] = hoverinfo
    return trace


def _stored_sweep_traces(sweep: Sweep, index: int) -> list[dict[str, Any]]:
    """Return the dashed reference traces for one stored sweep.

    A stored sweep plots its voltage (Current Clamp) or total current
    (Voltage Clamp) in the response row and its stimulus in the stimulus row,
    both dashed in the stored color and excluded from hover.  ``meta.sweep``
    is ``-1``, which marks the traces as stored references rather than part
    of a current sweep.

    Args:
        sweep: The stored sweep.
        index: Position of the sweep among the stored traces; picks the
            fallback color and label when the sweep has none.

    Returns:
        The response-row trace, which shows in the legend, then the
        stimulus-row trace.
    """
    color = sweep.color or STORED_TRACE_COLORS[index % len(STORED_TRACE_COLORS)]
    label = sweep.label or f"Stored {index + 1}"
    time_axis = _time_axis(sweep.time)
    response = (
        sweep.voltage if sweep.clamp_mode == CURRENT_CLAMP else sweep.total_current
    )
    return [
        _trace_dict(
            time_axis,
            y,
            name=label,
            row=row,
            line={"color": color, "dash": "dash"},
            visible=True,
            showlegend=row == 1,
            legend="legend",
            meta={"sweep": -1},
            hoverinfo="skip",
        )
        for row, y in ((1, response), (3, sweep.stimulus))
    ]


def build_stored_traces(
    stored_traces: list[Sweep], start: int = 0
) -> list[dict[str, Any]]:
    """Build stored reference traces to add to a figure already in the browser.

    The traces are the ones :func:`build_figure` appends for the same stored
    sweeps, with their subplot axes set, so ``Plotly.addTraces`` places them
    in the right rows.  Adding them after a figure's last trace, together
    with the legend change from :func:`response_legend_state`, gives the
    figure :func:`build_figure` would build with them included.

    Args:
        stored_traces: The stored sweeps to plot.
        start: Position of the first of them among all stored traces; picks
            the fallback color and label of a sweep that has none.

    Returns:
        Two trace dicts per stored sweep: its response, then its stimulus.
    """
    return [
        trace
        for i, sweep in enumerate(stored_traces, start=start)
        for trace in _stored_sweep_traces(sweep, i)
    ]


def response_legend_state(
    current_sweeps: list[Sweep], n_stored: int
) -> tuple[list[int], bool]:
    """Return the response-row legend entries of the current sweeps and their state.

    :func:`build_figure` hides the response-row legend when the row has a
    single entry, since the y-axis label names it.  Stored traces add entries
    to that row, so storing the first one shows the legend for a lone Voltage
    trace, and clearing them hides it again.  The entries belong to the first
    sweep, which comes first in the figure: its voltage (Current Clamp), or
    its total current followed by each channel current (Voltage Clamp).

    Args:
        current_sweeps: The sweeps plotted in the figure.
        n_stored: Number of stored traces the figure holds.

    Returns:
        The trace indices of the current sweeps' response-row legend
        entries, and whether they show in the legend.  The list is empty
        when there are no current sweeps.
    """
    if not current_sweeps:
        return [], False
    first = current_sweeps[0]
    if first.clamp_mode == CURRENT_CLAMP:
        indices = [0]
    else:
        indices = list(range(1 + len(first.channel_currents)))
    return indices, len(indices) + n_stored > 1


@functools.cache
def _base_layout(is_vc: bool, hovermode: str | bool) -> dict[str, Any]:
    """Return the figure layout: three shared-x subplot rows, labels and legends.

    The layout does not depend on the traces, so it is built once per clamp
    mode and hover mode with ``make_subplots`` and cached.  Callers must copy
    the result before changing it.

    Args:
        is_vc: Whether the figure is for Voltage Clamp, which swaps the
            response-row and stimulus-row y-axis labels.
        hovermode: The figure's ``hovermode``.

    Returns:
        The layout as a Plotly layout dict.
    """
    rows = len(_SUBPLOT_ROW_HEIGHTS)
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        row_heights=_SUBPLOT_ROW_HEIGHTS,
        vertical_spacing=_SUBPLOT_VERT_SPACING,
    )

    # Y-axis labels.
    if is_vc:
        fig.update_yaxes(title_text="Current (µA/cm²)", row=1, col=1)
        fig.update_yaxes(title_text="Voltage (mV)", row=3, col=1)
    else:
        fig.update_yaxes(title_text="Voltage (mV)", row=1, col=1)
        fig.update_yaxes(title_text="Current (µA/cm²)", row=3, col=1)

    fig.update_yaxes(title_text="Gating", row=2, col=1, range=[0, 1])
    fig.update_xaxes(title_text="Time (ms)", row=3, col=1)

    # Compute paper-coordinate y of the top of each subplot row so each
    # legend can be anchored inside its own subplot.
    _scale = (1.0 - (rows - 1) * _SUBPLOT_VERT_SPACING) / sum(_SUBPLOT_ROW_HEIGHTS)
    _row1_top = 1.0
    _row2_top = _row1_top - _SUBPLOT_ROW_HEIGHTS[0] * _scale - _SUBPLOT_VERT_SPACING

    _legend_common = dict(
        orientation="v",
        x=0.99,
        xanchor="right",
        bgcolor="rgba(255,255,255,0.7)",
        borderwidth=0,
    )

    fig.update_layout(
        autosize=True,
        margin=_PLOT_MARGIN,
        hovermode=hovermode,
        showlegend=True,
        legend=dict(**_legend_common, y=_row1_top, yanchor="top"),
        legend2=dict(**_legend_common, y=_row2_top, yanchor="top"),
    )
    return fig.to_dict()["layout"]


def build_figure(
    current_sweeps: list[Sweep],
    visibility: TraceVisibility,
    clamp_mode: str,
    stored_traces: list[Sweep] | None = None,
    show_hover: bool = True,
) -> dict[str, Any]:
    """Build a Plotly figure from current sweeps and stored reference traces.

    Current sweeps are rendered with visibility-flag filtering applied via
    Plotly's ``visible`` property so that the subplot layout remains fixed
    regardless of which traces are toggled.  This allows ``react-plotly.js``
    to use the efficient ``Plotly.react()`` path instead of a full rebuild.

    Stored traces are oscilloscope-style background reference snapshots,
    rendered with dashed faded lines; only voltage (CC) or total_current (VC)
    and stimulus are plotted.

    Both **Current Clamp** and **Voltage Clamp** use a fixed 3-row layout.
    In Voltage Clamp mode all ion current channels are overlaid on a single
    subplot (row 1) with each channel identified by a fixed color from
    ``CHANNEL_COLORS`` and a legend entry.

    When there are multiple current sweeps (multi-sweep mode), Plotly hover
    is suppressed on every trace (``hoverinfo="skip"``): a table of every
    quantity for every sweep is too large to show without hiding the plot.
    Instead, each current-sweep trace carries a readout description in its
    ``meta`` (``label``, ``column``, ``decimals``), which the client-side
    ``hover_readout.js`` module uses to show a small box beside the cursor
    listing the nearest trace's quantity for every sweep.  ``hovermode``
    still records whether tooltips are on, so the module follows the hover
    toggle.  Single-sweep modes keep the standard ``hovermode="x unified"``
    tooltip.

    To keep the payload the browser fetches small, trace values are float32,
    which is far finer than the plot or readout shows, and evenly spaced
    time samples are sent as ``x0``/``dx`` rather than as an ``x`` array per
    trace (see :func:`_time_axis`).

    The figure is returned as a plain dict, with trace values as numpy
    arrays; :func:`neuroclamp_ui.api.traces.put` encodes it for the browser.
    ``go.Figure(build_figure(...))`` gives the same figure as graph objects.

    Args:
        current_sweeps: Latest simulation result (1 sweep for standard runs,
            N sweeps for multi-sweep Step).
        visibility: Consolidated trace visibility flags.
        clamp_mode: Active UI clamp mode, used for layout and axis labels.
        stored_traces: Oscilloscope-style stored reference traces; rendered as
            faded dashed lines behind the live traces.
        show_hover: When ``True`` (default) the figure's ``hovermode`` is set
            to ``"x"`` (multi-sweep) or ``"x unified"`` (single-sweep).  When
            ``False``, ``hovermode`` is set to ``False`` to suppress tooltips
            and the multi-sweep readout.

    Returns:
        A Plotly figure dict (``{"data": [...], "layout": {...}}``) with
        response, gating, and stimulus subplots.
    """
    is_vc = clamp_mode == VOLTAGE_CLAMP
    is_multi_sweep = len(current_sweeps) > 1

    # Both modes use a fixed 3-row layout.
    gating_row = 2
    stimulus_row = 3

    data: list[dict[str, Any]] = []

    # legend_entries[row] accumulates trace indices for traces shown in the
    # legend.  After all traces are added we suppress the legend for any row
    # that ended up with only one entry (y-axis label is sufficient there).
    legend_entries: dict[int, list[int]] = {1: [], gating_row: []}

    def _scatter(
        time_axis: dict[str, Any],
        y,
        name,
        row,
        color=None,
        visible=True,
        dash=None,
        width=None,
        hoverinfo=None,
        showlegend=True,
        legend_ref: str = "legend",
        sweep_index: int = -1,
        column: str = "",
    ):
        """Append a scattergl trace dict to the figure's data.

        Args:
            time_axis: The trace's x properties, from :func:`_time_axis`.
            y: Y-axis data values; plotted as ``_DISPLAY_DTYPE``.
            name: Trace name shown in the legend / hover.
            row: Subplot row number (1-based).
            color: Line color string; ``None`` lets Plotly choose.
            visible: Whether the trace is initially visible.
            dash: Line dash style (e.g. ``"dash"``); ``None`` for solid.
            width: Line width in pixels; ``None`` uses the default.
            hoverinfo: Plotly hoverinfo value (e.g. ``"skip"``); ``None``
                uses the default.
            showlegend: Whether this trace appears in the legend.
            legend_ref: Which Plotly legend object this trace belongs to
                (``"legend"`` for the response row, ``"legend2"`` for the
                gating row).
            sweep_index: Index of the sweep this trace belongs to.  ``-1``
                marks non-sweep traces (stored references).
            column: Header the multi-sweep hover readout shows for this
                trace's quantity (e.g. ``"V (mV)"``, ``"I_Na"``, ``"h"``).
                In multi-sweep mode a current-sweep trace with a column gets
                the readout keys ``label``, ``column`` and ``decimals`` in
                its ``meta``; otherwise ``meta`` holds only ``sweep``.
        """
        meta: dict = {"sweep": sweep_index}
        if is_multi_sweep and column and sweep_index >= 0:
            meta["label"] = current_sweeps[sweep_index].label
            meta["column"] = column
            meta["decimals"] = _READOUT_DECIMALS[row]
        line: dict = {"color": color} if color is not None else {}
        if dash is not None:
            line["dash"] = dash
        if width is not None:
            line["width"] = width
        if showlegend and row in legend_entries:
            legend_entries[row].append(len(data))
        data.append(
            _trace_dict(
                time_axis,
                y,
                name=name,
                row=row,
                line=line,
                visible=visible,
                showlegend=showlegend,
                legend=legend_ref,
                meta=meta,
                hoverinfo=hoverinfo,
            )
        )

    def _add_vc_currents(
        sweep: Sweep,
        time_axis: dict[str, Any],
        pfx: str,
        dash: str | None = None,
        hoverinfo: str | None = None,
        visibility: TraceVisibility | None = None,
        showlegend: bool = True,
        legend_ref: str = "legend",
        sweep_index: int = -1,
    ) -> None:
        """Add Voltage Clamp current traces for one sweep to the figure.

        Plots the summed total current followed by every per-channel
        current present on the sweep, in the order they appear in
        ``sweep.channel_currents``.

        Args:
            sweep: The sweep whose current data to plot.
            time_axis: The sweep's x properties, from :func:`_time_axis`,
                computed once by the caller and shared by every trace of the
                sweep.
            pfx: Label prefix prepended to each trace name.
            dash: Line dash style (e.g. ``"dash"``); ``None`` for solid.
            hoverinfo: Plotly hoverinfo value; ``None`` uses the default.
            visibility: Trace visibility flags; ``None`` treats every trace
                as visible.
            showlegend: Whether these traces appear in the legend.
            legend_ref: Which Plotly legend object these traces belong to.
            sweep_index: Index of the sweep this trace belongs to.  ``-1``
                marks non-sweep traces (stored references).
        """
        total_vis = visibility.total_current if visibility is not None else True
        _scatter(
            time_axis,
            sweep.total_current,
            f"{pfx}I_total",
            1,
            CHANNEL_COLORS.get("total_current"),
            visible=total_vis,
            width=_TOTAL_CURRENT_LINE_WIDTH,
            dash=dash,
            hoverinfo=hoverinfo,
            showlegend=showlegend,
            legend_ref=legend_ref,
            sweep_index=sweep_index,
            column="I_total",
        )
        for ch_name, vals in sweep.channel_currents.items():
            vis = (
                visibility.channel_currents.get(ch_name, True)
                if visibility is not None
                else True
            )
            label = _CURRENT_LABELS.get(ch_name, f"I_{ch_name}")
            _scatter(
                time_axis,
                vals,
                f"{pfx}{label}",
                1,
                CHANNEL_COLORS.get(ch_name),
                visible=vis,
                dash=dash,
                hoverinfo=hoverinfo,
                showlegend=showlegend,
                legend_ref=legend_ref,
                sweep_index=sweep_index,
                column=label,
            )

    # In multi-sweep mode every trace suppresses Plotly hover; the client-side
    # readout reads the per-trace ``meta`` instead.
    hi = "skip" if is_multi_sweep else None

    for sweep_idx, sweep in enumerate(current_sweeps):
        # Computed once per sweep; every trace of the sweep shares it.
        t = _time_axis(sweep.time)
        sweep_mode = sweep.clamp_mode
        pfx = f"{sweep.label} " if sweep.label else ""
        stim_label = (
            "Stimulus (µA/cm²)" if sweep_mode == CURRENT_CLAMP else "Command (mV)"
        )
        # Show legend only for the first sweep; subsequent sweeps share the
        # same colors so their legend entries would be duplicates.
        sl = sweep_idx == 0

        if sweep_mode == CURRENT_CLAMP:
            _scatter(
                t,
                sweep.voltage,
                f"{pfx}Voltage (mV)",
                1,
                CC_VOLTAGE_COLOR,
                visible=visibility.voltage,
                hoverinfo=hi,
                showlegend=sl,
                sweep_index=sweep_idx,
                column="V (mV)",
            )
        else:
            # Voltage Clamp: all currents overlaid on row 1 with channel colors.
            # Legend-eligible traces (first sweep) use an empty prefix so the
            # voltage-clamp command level doesn't appear in the legend label
            # (e.g. "I_total" not "100 mV I_total").  Plotly hover is
            # suppressed in multi-sweep mode, so the name is legend-only.
            vc_pfx = "" if sl else pfx
            _add_vc_currents(
                sweep,
                t,
                vc_pfx,
                hoverinfo=hi,
                visibility=visibility,
                showlegend=sl,
                sweep_index=sweep_idx,
            )

        # Gating row is always present; traces are always added with their
        # visibility flags so the layout never changes on toggle.  All
        # gating traces use bare variable names regardless of sweep so the
        # legend always shows "n", "m", "h", "sNa12", … — never a stimulus
        # prefix.
        for gv_name, gv_vals in sweep.channel_gating.items():
            vis = visibility.channel_gating.get(gv_name, True)
            _scatter(
                t,
                gv_vals,
                gv_name,
                gating_row,
                GATING_VAR_COLORS.get(gv_name),
                visible=vis,
                hoverinfo=hi,
                showlegend=sl,
                legend_ref="legend2",
                sweep_index=sweep_idx,
                column=gv_name,
            )

        _scatter(
            t,
            sweep.stimulus,
            stim_label,
            stimulus_row,
            STIMULUS_COLOR,
            hoverinfo=hi,
            showlegend=False,
            sweep_index=sweep_idx,
            column="Stim" if sweep_mode == CURRENT_CLAMP else "Cmd (mV)",
        )

    for i, sweep in enumerate(stored_traces or []):
        for trace in _stored_sweep_traces(sweep, i):
            # Only the response-row trace of a stored sweep shows in the legend.
            if trace["showlegend"]:
                legend_entries[1].append(len(data))
            data.append(trace)

    # Suppress legend for any subplot row that has only one entry — the
    # y-axis label is sufficient in that case.
    for row_traces in legend_entries.values():
        if len(row_traces) <= 1:
            for idx in row_traces:
                data[idx]["showlegend"] = False

    hovermode: str | bool = (
        ("x" if is_multi_sweep else "x unified") if show_hover else False
    )
    # Copied so that no caller or concurrent run shares the cached layout.
    layout = copy.deepcopy(_base_layout(is_vc, hovermode))
    return {"data": data, "layout": layout}
