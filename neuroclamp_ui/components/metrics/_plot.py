"""Shared Plotly component for the analysis-sidebar plots."""

import plotly.graph_objects as go
import reflex as rx

from neuroclamp_ui import constants


def analysis_plot(figure: rx.Var) -> rx.Component:
    """Render an analysis figure as a full-width Plotly chart.

    Every analysis plot gets :data:`neuroclamp_ui.constants.PLOT_CONFIG`, so
    the modebar is the same across the sidebar and the main trace plot.

    Args:
        figure: ``AnalysisState`` figure var holding the Plotly figure JSON.

    Returns:
        An ``rx.plotly`` component with the shared plot config.
    """
    return rx.plotly(
        data=figure.to(go.Figure),
        width="100%",
        config=constants.PLOT_CONFIG,
    )
