"""Sweep overlay controls and trace visibility popover."""

import reflex as rx

from neuroclamp_ui.channels import CHANNELS
from neuroclamp_ui.constants import CURRENT_CLAMP
from neuroclamp_ui.state import SimulationState
from neuroclamp_ui.state.log import LogState
from neuroclamp_ui.state.neuron import NeuronState
from neuroclamp_ui.state.protocol import ProtocolState
from neuroclamp_ui.state.visibility import VisibilityState


def _trace_checkbox(label: str, var: rx.Var, handler) -> rx.Component:
    """Render a single trace visibility checkbox.

    Args:
        label: Display text next to the checkbox.
        var: State var bound to the checkbox checked state.
        handler: Event handler called on change.

    Returns:
        An hstack containing a checkbox and label.
    """
    return rx.hstack(
        rx.checkbox(
            checked=var,
            on_change=handler,
        ),
        rx.text(label, size="1"),
        spacing="2",
        align="center",
    )


def _section_label(text: str) -> rx.Component:
    """Render a bold gray section header inside the popover.

    Args:
        text: Header text to display.

    Returns:
        A styled text component used as a section label.
    """
    return rx.text(text, size="1", weight="bold", color="gray")


def _channel_trace_group(
    header: str,
    visible_var: rx.Var,
    current_label: str,
    current_var: rx.Var,
    current_handler,
    gating_label: str,
    gating_var: rx.Var,
    gating_handler,
    *,
    include_current: bool = True,
    include_gating: bool = True,
) -> rx.Component:
    """Render a per-channel group with optional current and gating checkboxes.

    The group is wrapped in ``rx.cond`` and only rendered when the channel is
    on the active preset (i.e. visible in the neuron panel).

    Args:
        header: Section header text (e.g. ``"Ih (HCN)"``).
        visible_var: Boolean predicate indicating whether the channel is on
            the active preset.  Typically
            ``NeuronState.visible_channel_ids.contains(ch.id)``.
        current_label: Label for the current trace checkbox.
        current_var: State var for current trace visibility.
        current_handler: Event handler for current trace checkbox.
        gating_label: Label for the gating trace checkbox.
        gating_var: State var for gating trace visibility (ignored when
            ``include_gating`` is False).
        gating_handler: Event handler for gating trace checkbox (ignored
            when ``include_gating`` is False).
        include_current: When False, omit the current checkbox. Use False for
            current clamp mode where additional channel currents are not plotted.
        include_gating: When False, omit the gating checkbox.  Use False for
            channels with no gating variables (NaL, KL).

    Returns:
        A fragment containing the conditional channel group.
    """
    rows: list[rx.Component] = []
    if include_current:
        rows.append(_trace_checkbox(current_label, current_var, current_handler))
    if include_gating:
        rows.append(_trace_checkbox(gating_label, gating_var, gating_handler))
    return rx.cond(
        visible_var,
        rx.fragment(
            rx.separator(),
            _section_label(header),
            *rows,
        ),
    )


def _spec_for_channel(ch):
    """Build a per-channel trace spec tuple.

    For channels with no gating variables (NaL, KL) the gating var/handler
    slots are filled with the current's var/handler as harmless
    placeholders — they're never read because the spec's trailing
    ``has_gating`` flag drives ``include_gating=False`` in the renderer.

    Args:
        ch: A :class:`ChannelMeta` from the registry.

    Returns:
        A 9-tuple ``(header, visible, current_label, current_var,
        current_handler, gating_label, gating_var, gating_handler,
        has_gating)``.
    """
    has_gating = bool(ch.gating_vars)
    current_var = getattr(VisibilityState, ch.current_visibility_field)
    current_handler = getattr(VisibilityState, f"set_{ch.current_visibility_field}")
    if has_gating:
        gating_var = getattr(VisibilityState, ch.gating_visibility_field)
        gating_handler = getattr(VisibilityState, f"set_{ch.gating_visibility_field}")
    else:
        gating_var = current_var
        gating_handler = current_handler
    return (
        ch.label,
        NeuronState.visible_channel_ids.contains(ch.id),
        ch.current_label,
        current_var,
        current_handler,
        ch.gating_label,
        gating_var,
        gating_handler,
        has_gating,
    )


# Per-channel trace specs.  One spec per registry entry; the popover renders
# every channel as its own sub-group containing a current and (optionally) a
# joint gating checkbox.  ``has_gating`` (final tuple element) is decided
# per-channel based on whether the channel has any gating variables — NaL and
# KL are leaks with no gates and therefore render as current-only groups.
_PER_CHANNEL_TRACE_SPECS = [_spec_for_channel(ch) for ch in CHANNELS]


def _per_channel_section(*, include_current: bool = True) -> rx.Component:
    """Render conditional trace groups for every channel in the registry.

    Each group is only shown when the corresponding channel is on the
    active preset.

    Args:
        include_current: When False, omit the current checkbox from each
            group.  Pass False for current clamp mode where channel
            currents are not plotted.

    Returns:
        A fragment containing all per-channel trace groups.
    """
    return rx.fragment(
        *[
            _channel_trace_group(
                header,
                visible,
                current_label,
                current_var,
                current_handler,
                gating_label,
                gating_var,
                gating_handler,
                include_current=include_current,
                include_gating=has_gating,
            )
            for (
                header,
                visible,
                current_label,
                current_var,
                current_handler,
                gating_label,
                gating_var,
                gating_handler,
                has_gating,
            ) in _PER_CHANNEL_TRACE_SPECS
        ]
    )


def _cc_popover_content() -> rx.Component:
    """Popover content for current clamp trace visibility.

    Organizes checkboxes into a Response section followed by a per-channel
    sub-group for each channel on the active preset that has gating
    variables to toggle.

    Returns:
        A scrollable vstack of labeled checkbox groups.
    """
    return rx.vstack(
        _section_label("Response"),
        _trace_checkbox(
            "Voltage",
            VisibilityState.show_voltage,
            VisibilityState.set_show_voltage,
        ),
        _per_channel_section(include_current=False),
        spacing="1",
        padding="2",
        max_height="60vh",
        overflow_y="auto",
    )


def _vc_popover_content() -> rx.Component:
    """Popover content for voltage clamp trace visibility.

    Organizes checkboxes into a Currents section (Total current followed
    by a per-channel sub-group for each channel on the active preset).

    Returns:
        A scrollable vstack of labeled checkbox groups.
    """
    return rx.vstack(
        _section_label("Currents"),
        _trace_checkbox(
            "Total current",
            VisibilityState.show_total_current,
            VisibilityState.set_show_total_current,
        ),
        _per_channel_section(),
        spacing="1",
        padding="2",
        max_height="60vh",
        overflow_y="auto",
    )


def _trace_visibility_popover() -> rx.Component:
    """Render the Traces popover button with mode-conditional content.

    Returns:
        A popover root containing a trigger button and the appropriate
        popover content for the current clamp mode.
    """
    return rx.popover.root(
        rx.popover.trigger(
            rx.button(
                "\U0001f441 Traces",
                size="1",
                variant="soft",
            ),
        ),
        rx.popover.content(
            rx.cond(
                ProtocolState.clamp_mode == CURRENT_CLAMP,
                _cc_popover_content(),
                _vc_popover_content(),
            ),
        ),
    )


def _chip(sweep, color_scheme: str | None = None) -> rx.Component:
    """Render a color-coded badge for a sweep or stored trace.

    Args:
        sweep: Anything with ``label`` and ``color``, such as a
            ``StoredTraceChip``.
        color_scheme: Optional Radix color scheme (e.g. ``"orange"`` for stored
            traces).

    Returns:
        A badge component showing the sweep color dot and label.
    """
    extra = {"color_scheme": color_scheme} if color_scheme is not None else {}
    return rx.badge(
        rx.box(
            width="10px",
            height="10px",
            border_radius="50%",
            background_color=sweep.color,
            display="inline-block",
            margin_right="4px",
        ),
        sweep.label,
        variant="outline",
        **extra,
    )


def _stored_chip(sweep) -> rx.Component:
    """Render a badge for a stored trace (for use with rx.foreach).

    Args:
        sweep: The stored trace's ``StoredTraceChip``.

    Returns:
        The stored trace's badge.
    """
    return _chip(sweep)


def _export_button() -> rx.Component:
    """Button that downloads the latest result's traces as a CSV file.

    Disabled while there is no result or a simulation is running.

    Returns:
        The Export CSV button.
    """
    return rx.button(
        rx.icon("download"),
        "Export CSV",
        on_click=SimulationState.export_csv,
        size="1",
        variant="soft",
        disabled=~SimulationState.has_result | SimulationState.is_running,
    )


def sweep_manager() -> rx.Component:
    """Trace visibility popover and stored-trace management bar.

    Returns:
        A vstack containing the Traces popover button, hover toggle, Logs and
        Export buttons, and the stored-trace controls (Store, Clear Stored).
    """
    return rx.vstack(
        rx.hstack(
            _trace_visibility_popover(),
            rx.tooltip(
                rx.icon_button(
                    rx.icon("crosshair"),
                    on_click=SimulationState.toggle_hover,
                    size="1",
                    variant=rx.cond(SimulationState.show_hover, "soft", "outline"),
                    color_scheme=rx.cond(SimulationState.show_hover, "gray", "gray"),
                    aria_label="Toggle hover tooltips",
                ),
                content=rx.cond(
                    SimulationState.show_hover,
                    "Hide hover tooltips",
                    "Show hover tooltips",
                ),
            ),
            rx.separator(orientation="vertical"),
            rx.button(
                rx.icon("scroll-text"),
                "Logs",
                on_click=LogState.toggle_log_panel,
                size="1",
                variant="soft",
            ),
            _export_button(),
            rx.separator(orientation="vertical"),
            rx.text("Stored:", size="2", weight="bold"),
            rx.foreach(SimulationState.stored_trace_chips, _stored_chip),
            rx.tooltip(
                rx.button(
                    "Store",
                    on_click=SimulationState.store_trace,
                    size="1",
                    variant="soft",
                    color_scheme="blue",
                    disabled=(
                        ~SimulationState.has_result | SimulationState.is_multi_sweep
                    ),
                ),
                content=rx.cond(
                    SimulationState.is_multi_sweep,
                    "Store is unavailable for multi-sweep protocols",
                    "Store current trace as a reference overlay",
                ),
            ),
            rx.button(
                "Clear Stored",
                on_click=SimulationState.clear_stored_traces,
                size="1",
                variant="soft",
                color_scheme="red",
                disabled=~SimulationState.has_stored_traces,
            ),
            spacing="2",
            align="center",
            wrap="wrap",
            width="100%",
        ),
        width="100%",
        padding_x="4",
        padding_y="2",
        id="ps-sweep-manager",
    )
