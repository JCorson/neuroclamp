"""Hyperpolarization figure (sag ratio and rebound spike count)."""

import plotly.graph_objects as go

from neuroclamp_ui.plotting._layout import ANALYSIS_FIGURE_LAYOUT

# Lowest top of the sag ratio axis, so that the residue of a passive response
# (ratios far below 0.01) reads as no sag instead of filling the axis.
_MIN_RATIO_AXIS_MAX = 0.1


def build_hyperpolarization_figure(hyp_data: dict) -> go.Figure:
    """Build a Plotly sag/rebound figure from serialized hyperpolarization results.

    Renders sag ratio (left y-axis, teal) and rebound spike count (right
    y-axis, orange) plotted against injected current (µA/cm²).  Steps with zero
    rebound spikes are included as zero in the rebound trace.  A step with no
    sag ratio (``None``) is a gap, and an annotation says so when no step has
    one.  Hovering over either trace shows all of the step's values, including
    the sag amplitude in mV, which is available without a ratio.

    Args:
        hyp_data: Dict with keys ``current_steps``, ``sag_amplitudes``,
            ``sag_ratios``, and ``rebound_spike_counts``, each a list aligned
            by index.

    Returns:
        A Plotly :class:`go.Figure` ready to be serialized and sent to the UI.
    """
    currents = hyp_data["current_steps"]
    sag_amps = hyp_data["sag_amplitudes"]
    sag_ratios = hyp_data["sag_ratios"]
    rebound_counts = hyp_data["rebound_spike_counts"]
    hover = [
        f"Current: {current:.2f} µA/cm²"
        f"<br>Sag ratio: {'—' if ratio is None else f'{ratio:.2f}'}"
        f"<br>Sag amplitude: {amplitude:.1f} mV"
        f"<br>Rebound spikes: {count}"
        for current, ratio, amplitude, count in zip(
            currents, sag_ratios, sag_amps, rebound_counts, strict=True
        )
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=currents,
            y=sag_ratios,
            mode="lines+markers",
            name="Sag ratio",
            connectgaps=False,
            hovertext=hover,
            hoverinfo="text",
            line=dict(color="#16a085"),
            marker=dict(size=6),
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=currents,
            y=rebound_counts,
            mode="lines+markers",
            name="Rebound spikes",
            hovertext=hover,
            hoverinfo="text",
            line=dict(color="#e67e22", dash="dash"),
            marker=dict(size=6, symbol="triangle-up"),
            yaxis="y2",
        )
    )
    ratios = [ratio for ratio in sag_ratios if ratio is not None]
    fig.update_layout(
        **ANALYSIS_FIGURE_LAYOUT,
        xaxis_title="Current (µA/cm²)",
        yaxis=dict(
            title="Sag ratio",
            color="#16a085",
            range=[0.0, max(_MIN_RATIO_AXIS_MAX, 1.05 * max(ratios, default=0.0))],
            showticklabels=bool(ratios),
        ),
        yaxis2=dict(
            title="Rebound spikes",
            overlaying="y",
            side="right",
            color="#e67e22",
            tickformat="d",
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10),
        ),
    )
    if not ratios:
        # Below the current axis title, where it cannot cover the rebound trace.
        fig.update_layout(margin_b=65)
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.0,
            yshift=-47,
            xanchor="center",
            yanchor="top",
            text="No sag ratio: it needs a baseline and step without spikes",
            showarrow=False,
            font=dict(size=10),
        )
    return fig
