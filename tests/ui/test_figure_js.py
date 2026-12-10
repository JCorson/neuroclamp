"""Behavior tests for the Plotly-JS render helpers in ``_figure_js``."""

import os
import re

import pytest

# Reflex is not strictly imported here, but importing neuroclamp_ui state
# transitively pulls Reflex; keep the testing-env guard for safety.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_figure_js.py::setup")
pytest.importorskip("reflex")

from neuroclamp_ui.constants import HOVER_READOUT_ID  # noqa: E402
from neuroclamp_ui.state._figure_js import (  # noqa: E402
    _HOVER_READOUT_JS,
    _render_fetch_figure_js,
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
        "/*POST_JS*/",
    ):
        assert placeholder not in fetch_js
    # Caller-supplied values must reach the rendered body — otherwise the
    # browser would fetch the wrong figure or run the wrong post-swap JS.
    assert "abcdef" in fetch_js
    assert "POST_JS_BODY" in fetch_js
    assert "http://example.test" in fetch_js


def test_hover_readout_js_targets_readout_box_and_has_no_placeholders() -> None:
    """The readout module is injected verbatim, so it must be runnable as is.

    It looks the readout box up by id, so the id it uses must match the one
    ``trace_display`` renders.
    """
    assert re.search(r"/\*[A-Z_]+\*/", _HOVER_READOUT_JS) is None
    assert f'"{HOVER_READOUT_ID}"' in _HOVER_READOUT_JS
