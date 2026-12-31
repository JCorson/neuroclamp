"""Plotly trace display component: stacked subplots with sweep overlay."""

import reflex as rx

from neuroclamp_ui.constants import HOVER_READOUT_ID, PLOT_CONFIG
from neuroclamp_ui.state import SimulationState


def trace_display() -> rx.Component:
    """Main plot area: stacked Plotly subplots with sweep overlays.

    Also holds the multi-sweep hover readout: an empty, absolutely positioned
    box that ``js/hover_readout.js`` fills and moves beside the cursor, and a
    hidden, empty ``rx.plotly`` that loads plotly.js for the trace plot.

    Returns:
        The plot container component.
    """
    # Both the plot div and the placeholder are always in the DOM.
    # Toggling display (not DOM presence) avoids the first-run problem where
    # Plotly.react is called before the browser has computed the div's layout.
    # rx.cond would add a wrapper element that breaks height:100% propagation.
    # The readout box has no children and fixed props, so React never
    # re-renders over the contents and position the script gives it.  It
    # ignores pointer events so it never takes the cursor off the plot.
    return rx.box(
        rx.box(
            id="ps-trace-plot",
            width="100%",
            height="100%",
            display=rx.cond(SimulationState.has_result, "block", "none"),
        ),
        # js/fetch_figure.js draws with window.Plotly, which exists only once
        # an rx.plotly component has mounted.  The analysis-sidebar charts
        # mount only when a run has data for them and the panel is open, so
        # this one is mounted unconditionally.  The wrapper is hidden rather
        # than the chart because Plotly's resize rejects a chart whose own
        # display is none.
        rx.box(rx.plotly(config=PLOT_CONFIG), display="none"),
        rx.box(
            id=HOVER_READOUT_ID,
            position="absolute",
            display="none",
            pointer_events="none",
            z_index="10",
            padding="4px 8px",
            border="1px solid var(--gray-6)",
            border_radius="4px",
            background="var(--gray-1)",
            color="var(--gray-12)",
            opacity="0.95",
            font_family="monospace",
            font_size="11px",
            line_height="1.35",
            white_space="nowrap",
            box_shadow="0 2px 6px rgba(0, 0, 0, 0.2)",
        ),
        rx.center(
            rx.vstack(
                rx.icon("chart-line", size=48, color="gray"),
                rx.text(
                    "Run a simulation to see traces",
                    size="3",
                    color="gray",
                ),
                spacing="3",
                align="center",
            ),
            display=rx.cond(SimulationState.has_result, "none", "flex"),
            height="400px",
        ),
        position="relative",
        width="100%",
        height="100%",
    )
