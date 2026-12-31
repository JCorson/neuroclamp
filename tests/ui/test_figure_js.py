"""Behavior tests for the Plotly-JS render helpers in ``_figure_js``."""

import json
import os
import re

import pytest

# Reflex is not strictly imported here, but importing neuroclamp_ui state
# transitively pulls Reflex; keep the testing-env guard for safety.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_figure_js.py::setup")
pytest.importorskip("reflex")

from neuroclamp_ui.constants import HOVER_READOUT_ID, PLOT_CONFIG  # noqa: E402
from neuroclamp_ui.state._figure_js import (  # noqa: E402
    _HOVER_READOUT_JS,
    _render_fetch_figure_js,
    _render_stored_traces_js,
    _render_sweep_highlight_js,
)


def test_no_stale_placeholder_tokens_remain_after_render() -> None:
    """Both helpers substitute every placeholder they advertise.

    A stale ``/*FOO*/`` token in the rendered output would be a JavaScript
    syntax error in the browser (an unterminated comment / orphan
    expression), so this is the load-bearing behavior contract: the
    renderers must replace every placeholder, not just the ones the caller
    happens to read back.
    """
    sweep_js = _render_sweep_highlight_js(selected_sweep=2)
    for placeholder in (
        "/*SELECTED_SWEEP*/",
        "/*DIM_OPACITY*/",
        "/*HOVER_WIDTH*/",
        "/*DIM_WIDTH*/",
    ):
        assert placeholder not in sweep_js

    fetch_js = _render_fetch_figure_js(
        token="abcdef",
        post_js="POST_JS_BODY",
        api_url="http://example.test",
    )
    for placeholder in (
        "/*API_URL*/",
        "/*TOKEN*/",
        "/*DARK_AXIS_STYLE*/",
        "/*PLOT_CONFIG*/",
        "/*POST_JS*/",
    ):
        assert placeholder not in fetch_js
    # Caller-supplied values must reach the rendered body — otherwise the
    # browser would fetch the wrong figure or run the wrong post-swap JS.
    assert "abcdef" in fetch_js
    assert "POST_JS_BODY" in fetch_js
    assert "http://example.test" in fetch_js


@pytest.mark.parametrize("token", ["abcdef", ""])
@pytest.mark.parametrize("restore_highlight", [True, False])
def test_stored_traces_js_substitutes_every_placeholder(
    token: str, restore_highlight: bool
) -> None:
    """The stored-traces renderer leaves no placeholder and passes its values through.

    Args:
        token: Payload token, or empty for the removal script.
        restore_highlight: Whether the figure has several sweeps.
    """
    js = _render_stored_traces_js(
        token=token,
        post_js="POST_JS_BODY",
        api_url="http://example.test",
        restore_highlight=restore_highlight,
    )
    assert re.search(r"/\*[A-Z_]+\*/", js) is None
    assert f'var token = "{token}";' in js
    assert "POST_JS_BODY" in js
    assert "http://example.test" in js
    assert ("true &&" if restore_highlight else "false &&") in js


def test_sweep_highlight_js_without_seed_keeps_client_selection() -> None:
    """With no seed, the highlight keeps the sweep the browser has selected.

    Set up again after stored traces change, the highlight must not reset a
    selection the server never sees.
    """
    js = _render_sweep_highlight_js(selected_sweep=None)
    assert "/*SELECTED_SWEEP*/" not in js
    assert (
        "S.selectedSweep = (typeof S.selectedSweep === 'number' "
        "? S.selectedSweep : -1);" in js
    )


def test_hover_readout_js_targets_readout_box_and_has_no_placeholders() -> None:
    """The readout module is injected verbatim, so it must be runnable as is.

    It looks the readout box up by id, so the id it uses must match the one
    ``trace_display`` renders.
    """
    assert re.search(r"/\*[A-Z_]+\*/", _HOVER_READOUT_JS) is None
    assert f'"{HOVER_READOUT_ID}"' in _HOVER_READOUT_JS


def test_hover_readout_js_reads_uniform_time_axis() -> None:
    """The readout finds samples on traces sent with ``x0``/``dx``.

    ``build_figure`` sends evenly spaced time as ``x0``/``dx`` with no ``x``
    array, so the readout must index those traces from the spacing and the
    resolved sample count rather than skip them for lacking ``x``.
    """
    for token in ("t.x0", "t.dx", "t._length"):
        assert token in _HOVER_READOUT_JS


def test_sweep_highlight_js_reads_uniform_time_axis() -> None:
    """Sweep resolution indexes traces sent with ``x0``/``dx``.

    Without this, hover-highlight and click-select would find no sweep on a
    figure whose traces carry no ``x`` array.
    """
    sweep_js = _render_sweep_highlight_js(selected_sweep=-1)
    for token in ("_fd.x0", "_fd.dx", "_fd._length"):
        assert token in sweep_js


def test_sweep_highlight_js_targets_the_trace_plot_by_id() -> None:
    """Sweep selection looks up the trace plot by id, not by Plotly's class.

    The page holds other Plotly charts (the hidden one in ``trace_display``
    and the analysis-sidebar charts), so a class selector could match one of
    them instead.
    """
    sweep_js = _render_sweep_highlight_js(selected_sweep=-1)
    assert "getElementById('ps-trace-plot')" in sweep_js
    assert ".js-plotly-plot" not in sweep_js


def test_fetch_figure_js_passes_plot_config_to_plotly() -> None:
    """The main trace plot gets the shared Plotly config, Share button hidden.

    The trace plot is drawn by ``Plotly.react`` in ``fetch_figure.js`` rather
    than by ``rx.plotly``, so the config has to reach it through the template.
    """
    js = _render_fetch_figure_js(
        token="abcdef", post_js="", api_url="http://example.test"
    )
    assert json.dumps(PLOT_CONFIG) in js
