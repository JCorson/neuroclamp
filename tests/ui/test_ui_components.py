"""Smoke tests for UI component instantiation."""

import pytest

pytest.importorskip("reflex")


def _label_present(component, label: str) -> bool:
    """Return True if ``label`` appears as visible text in the component tree.

    Checks the component's repr, which Reflex populates with all rendered text
    contents including checkbox labels.

    Args:
        component: Any Reflex component.
        label: The label string to search for.

    Returns:
        True when the label is found in the rendered component output.
    """
    return label in repr(component)


def test_neuron_panel_renders_without_error():
    """Instantiating neuron_panel must not raise a TypeError."""
    from neuroclamp_ui.components.neuron_panel import neuron_panel

    neuron_panel()  # must not raise TypeError


def test_protocol_panel_renders_without_error():
    """Instantiating protocol_panel must not raise a TypeError."""
    from neuroclamp_ui.components.protocol_panel import protocol_panel

    protocol_panel()


def test_protocol_param_schema_covers_all_protocols():
    """Schema keys must match every (clamp_mode, protocol_type) pair.

    Every protocol exposed via ``CURRENT_PROTOCOLS`` / ``VOLTAGE_PROTOCOLS``
    must have a schema entry, and the schema must not contain entries for
    protocols that are not advertised in the UI dropdown.  This catches the
    "added a protocol but forgot the schema entry" failure mode.
    """
    from neuroclamp.constants import (
        CURRENT_CLAMP,
        CURRENT_PROTOCOLS,
        VOLTAGE_CLAMP,
        VOLTAGE_PROTOCOLS,
    )
    from neuroclamp_ui.components.protocol_panel import _PROTOCOL_PARAM_SCHEMA

    expected = {(CURRENT_CLAMP, p) for p in CURRENT_PROTOCOLS} | {
        (VOLTAGE_CLAMP, p) for p in VOLTAGE_PROTOCOLS
    }
    assert set(_PROTOCOL_PARAM_SCHEMA.keys()) == expected


def test_protocol_param_schema_attrs_resolve_on_state():
    """Every schema ``attr`` must resolve to a ``ProtocolState`` field + setter.

    The data-driven builder calls ``getattr(ProtocolState, f.attr)`` and
    ``getattr(ProtocolState, f"set_{f.attr}")`` for each schema entry; this
    test catches typos or missing handlers at static-data time rather than at
    render time.
    """
    from neuroclamp_ui.components.protocol_panel import _PROTOCOL_PARAM_SCHEMA
    from neuroclamp_ui.state.protocol import ProtocolState

    for (clamp_mode, protocol_type), fields in _PROTOCOL_PARAM_SCHEMA.items():
        for field in fields:
            assert hasattr(ProtocolState, field.attr), (
                f"{clamp_mode}/{protocol_type}: ProtocolState has no attribute "
                f"{field.attr!r}"
            )
            assert hasattr(ProtocolState, f"set_{field.attr}"), (
                f"{clamp_mode}/{protocol_type}: ProtocolState has no setter "
                f"set_{field.attr!r}"
            )


def _protocol_schema_keys():
    """Return all (clamp_mode, protocol_type) keys from the schema.

    Used to parametrize the per-entry render test so the schema is the
    single source of truth — adding a new protocol entry automatically
    extends the test matrix.
    """
    from neuroclamp_ui.components.protocol_panel import _PROTOCOL_PARAM_SCHEMA

    return list(_PROTOCOL_PARAM_SCHEMA.keys())


@pytest.mark.parametrize("clamp_mode,protocol_type", _protocol_schema_keys())
def test_build_param_form_renders_for_each_protocol(clamp_mode, protocol_type):
    """``_build_param_form`` must build without error for every schema entry."""
    from neuroclamp_ui.components.protocol_panel import (
        _PROTOCOL_PARAM_SCHEMA,
        _build_param_form,
    )

    fields = _PROTOCOL_PARAM_SCHEMA[(clamp_mode, protocol_type)]
    _build_param_form(fields)


def test_index_page_renders_without_error():
    """Instantiating the main index page must not raise."""
    from neuroclamp_ui.neuroclamp_ui import index

    index()


def test_index_page_runs_the_page_load_handler():
    """Each connection of the main page goes through handle_page_load."""
    from neuroclamp_ui.neuroclamp_ui import app
    from neuroclamp_ui.state import SimulationState

    assert app.get_load_events("/") == [SimulationState.handle_page_load]


def test_sweep_manager_renders_without_error():
    """Instantiating sweep_manager must not raise a TypeError."""
    from neuroclamp_ui.components.sweep_manager import sweep_manager

    sweep_manager()


def test_analysis_sidebar_renders_with_burst_data():
    """analysis_sidebar must render the new burst panel without error.

    The sidebar wires the burst summary into the Analysis sub-tab and the
    per-burst table into the new Bursts sub-tab; this smoke test ensures
    the surrounding tab structure still builds.
    """
    from neuroclamp_ui.components.metrics import analysis_sidebar

    analysis_sidebar()


def _spec_for_id(ui_id: str):
    """Return the ``_PER_CHANNEL_TRACE_SPECS`` entry for ``ui_id``."""
    from neuroclamp_ui.channels import CHANNELS
    from neuroclamp_ui.components.sweep_manager import _PER_CHANNEL_TRACE_SPECS

    idx = next(i for i, ch in enumerate(CHANNELS) if ch.id == ui_id)
    return _PER_CHANNEL_TRACE_SPECS[idx]


def test_channel_trace_group_excludes_current_when_flag_false():
    """_channel_trace_group with include_current=False must omit the current label.

    The current checkbox label (e.g. ``"I_Ih"``) must not appear in the rendered
    component while the gating label must still be present.
    """
    from neuroclamp_ui.components.sweep_manager import _channel_trace_group

    *positional, has_gating = _spec_for_id("ih")
    current_label, gating_label = positional[2], positional[5]
    comp = _channel_trace_group(
        *positional, include_current=False, include_gating=has_gating
    )
    assert not _label_present(comp, current_label), (
        f"Current label {current_label!r} must not appear when include_current=False"
    )
    assert _label_present(comp, gating_label), (
        f"Gating label {gating_label!r} must still appear when include_current=False"
    )


def test_channel_trace_group_includes_current_by_default():
    """_channel_trace_group must include the current checkbox by default.

    Both the current label (e.g. ``"I_Ih"``) and the gating label must appear
    in the rendered component.
    """
    from neuroclamp_ui.components.sweep_manager import _channel_trace_group

    *positional, has_gating = _spec_for_id("ih")
    current_label, gating_label = positional[2], positional[5]
    comp = _channel_trace_group(*positional, include_gating=has_gating)
    assert _label_present(comp, current_label), (
        f"Current label {current_label!r} must appear by default"
    )
    assert _label_present(comp, gating_label), (
        f"Gating label {gating_label!r} must appear by default"
    )


def test_channel_trace_group_skips_gating_when_no_gates():
    """Leaks (NaL, KL) have no gates — the gating checkbox must not appear."""
    from neuroclamp_ui.components.sweep_manager import _channel_trace_group

    *positional, has_gating = _spec_for_id("nal")
    assert has_gating is False
    current_label, gating_label = positional[2], positional[5]
    comp = _channel_trace_group(*positional, include_gating=has_gating)
    assert _label_present(comp, current_label), (
        f"Current label {current_label!r} must appear for a current-only group"
    )
    assert not _label_present(comp, gating_label), (
        f"Gating label {gating_label!r} must not appear for a leak channel"
    )


def test_cc_per_channel_section_gating_only():
    """In CC mode each channel sub-group hides current and (if applicable) shows gating.

    For every channel the current label must be absent.  Channels with
    gating variables must show their gating label; leak channels must not.
    """
    from neuroclamp_ui.channels import CHANNELS
    from neuroclamp_ui.components.sweep_manager import (
        _PER_CHANNEL_TRACE_SPECS,
        _channel_trace_group,
    )

    for ch, (*positional, has_gating) in zip(CHANNELS, _PER_CHANNEL_TRACE_SPECS):
        comp = _channel_trace_group(
            *positional, include_current=False, include_gating=has_gating
        )
        assert not _label_present(comp, ch.current_label), (
            f"Channel {ch.label!r}: {ch.current_label!r} must be absent in CC mode"
        )
        if has_gating:
            assert _label_present(comp, ch.gating_label), (
                f"Channel {ch.label!r}: {ch.gating_label!r} must be present in CC mode"
            )


def test_vc_per_channel_section_includes_current():
    """In VC mode each channel sub-group shows current; gating only when present."""
    from neuroclamp_ui.channels import CHANNELS
    from neuroclamp_ui.components.sweep_manager import (
        _PER_CHANNEL_TRACE_SPECS,
        _channel_trace_group,
    )

    for ch, (*positional, has_gating) in zip(CHANNELS, _PER_CHANNEL_TRACE_SPECS):
        comp = _channel_trace_group(
            *positional, include_current=True, include_gating=has_gating
        )
        assert _label_present(comp, ch.current_label), (
            f"Channel {ch.label!r}: {ch.current_label!r} must be present in VC mode"
        )
        if has_gating:
            assert _label_present(comp, ch.gating_label), (
                f"Channel {ch.label!r}: {ch.gating_label!r} must be present in VC mode"
            )


def test_per_channel_trace_specs_gate_on_visible_channel_ids():
    """Every registry channel's spec gates on visible_channel_ids.

    Regression for #355: the voltage-clamp popover previously hardcoded
    checkboxes for I_K / I_NaL / I_KL so they kept rendering on presets
    that omit those channels (Cortical Pyramidal, STN). The fix unified
    every channel into the registry-driven ``_PER_CHANNEL_TRACE_SPECS``
    loop, gating each group on ``NeuronState.visible_channel_ids``.
    This test pins that contract for every entry currently in the spec
    list, so a future refactor that adds a registry-driven entry
    without registry-driven gating (e.g. by reintroducing an
    always-true ``rx.Var.create(True)`` predicate) fails loudly here.
    Note that this test does not catch a regression of the original
    bug shape — hardcoded inline checkboxes outside the registry loop;
    that path is covered by the renderer tests above which iterate
    only registry-derived specs.
    """
    from neuroclamp_ui.channels import CHANNELS
    from neuroclamp_ui.components.sweep_manager import _PER_CHANNEL_TRACE_SPECS

    assert len(_PER_CHANNEL_TRACE_SPECS) == len(CHANNELS), (
        "_PER_CHANNEL_TRACE_SPECS must have one entry per registry channel; "
        f"got {len(_PER_CHANNEL_TRACE_SPECS)} specs vs {len(CHANNELS)} channels"
    )

    for ch, (_, visible_var, *_rest) in zip(CHANNELS, _PER_CHANNEL_TRACE_SPECS):
        js_expr = getattr(visible_var, "_js_expr", "")
        assert "visible_channel_ids" in js_expr, (
            f"Channel {ch.id!r}: visible_var must reference "
            f"NeuronState.visible_channel_ids; got {js_expr!r}"
        )
        assert f'includes("{ch.id}")' in js_expr, (
            f"Channel {ch.id!r}: visible_var must gate on "
            f'visible_channel_ids.contains("{ch.id}"); got {js_expr!r}'
        )


def test_log_panel_renders_without_error():
    """Instantiating log_panel must not raise a TypeError."""
    from neuroclamp_ui.components.log_panel import log_panel

    log_panel()


def test_trace_display_renders_without_error():
    """Instantiating trace_display must not raise a TypeError."""
    from neuroclamp_ui.components.trace_display import trace_display

    trace_display()


def test_trace_display_contains_hover_readout_box():
    """The plot container renders the box the multi-sweep hover readout fills."""
    from neuroclamp_ui.components.trace_display import trace_display
    from neuroclamp_ui.constants import HOVER_READOUT_ID

    assert HOVER_READOUT_ID in str(trace_display())


def test_tau_v_plot_helper_renders_without_error():
    """The private _tau_v_plot helper instantiates without raising.

    The component is wrapped in an ``rx.cond`` against
    ``AnalysisState.has_tau_v_data`` so that it only appears once a τ-V
    analysis has been computed; this smoke-tests its construction.
    """
    from neuroclamp_ui.components.metrics import _tau_v_plot

    _tau_v_plot()


def _find_components(component, cls) -> list:
    """Collect every instance of ``cls`` in a component tree.

    Args:
        component: Root Reflex component to walk.
        cls: Component class to collect.

    Returns:
        The matching components, in depth-first order.
    """
    found = [component] if isinstance(component, cls) else []
    for child in getattr(component, "children", []):
        found.extend(_find_components(child, cls))
    return found


def test_trace_display_always_loads_plotly():
    """The trace display mounts a Plotly component outside any condition.

    The trace plot is drawn with ``window.Plotly``, which only a mounted
    ``rx.plotly`` loads. A run that shows no analysis chart, such as
    Subthreshold Response, has no other component to load it.
    """
    from reflex_components_core.core.cond import Cond
    from reflex_components_plotly.plotly import Plotly

    from neuroclamp_ui.components.trace_display import trace_display

    display = trace_display()
    conditional = [
        plot
        for cond in _find_components(display, Cond)
        for plot in _find_components(cond, Plotly)
    ]

    assert len(_find_components(display, Plotly)) > len(conditional)


def test_every_analysis_plot_hides_the_share_button():
    """Each analysis-sidebar plot gets the shared config with Share hidden.

    plotly.js 4 shows a "Share chart" button that uploads the figure to Plotly
    Cloud unless the config sets ``showSendToCloud`` to false.
    """
    import reflex as rx
    from reflex_components_plotly.plotly import Plotly

    from neuroclamp_ui.components.metrics import analysis_sidebar
    from neuroclamp_ui.constants import PLOT_CONFIG

    plots = _find_components(analysis_sidebar(), Plotly)
    assert plots
    assert PLOT_CONFIG["showSendToCloud"] is False
    expected = str(rx.Var.create(PLOT_CONFIG))
    for plot in plots:
        assert str(plot.config) == expected


def test_iv_tab_shows_for_every_kind_of_data_it_plots():
    """The voltage-clamp tab renders for h∞ data alone, not only with I-V data.

    An Inactivation run has no I-V curve, so the tab's outer condition must
    also accept inactivation data or the h∞ plot is replaced by the
    placeholder.
    """
    from neuroclamp_ui.components.metrics.fi_gv_panel import _iv_curve_tab

    outer_condition = _iv_curve_tab().render()["children"][0]["cond_state"]

    for name in ("has_iv_data", "has_inactivation_data", "has_ca_transient_metrics"):
        assert name in outer_condition
