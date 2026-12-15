"""Pure Plotly-JS asset loaders + token substituters for SimulationState.

The JS modules under ``neuroclamp_ui/js/`` are loaded once at import and have a small
set of placeholder tokens (``/*API_URL*/``, ``/*TOKEN*/``, etc.) that get
substituted per call.  Loading + substitution is pure string work; pulling
it out of :class:`SimulationState` lets the state class focus on
state-coupled JS assembly (which still lives there because it depends on
``self._current_sweeps``, ``self.show_hover`` and friends).
"""

import json
import pathlib

from neuroclamp_ui import constants

#: Package-relative directory holding the JS templates.  The templates ship as
#: package data, so they resolve the same way from a source checkout and from
#: an installed wheel.
_JS_DIR = pathlib.Path(__file__).parents[1] / "js"

#: Client-side sweep highlight / selection module.  Injected via
#: ``rx.call_script()`` after every figure render in multi-sweep mode.
#: Placeholder tokens (``/*DIM_OPACITY*/``, ``/*HOVER_WIDTH*/``,
#: ``/*DIM_WIDTH*/``, ``/*SELECTED_SWEEP*/``) are substituted at call time
#: in :func:`_render_sweep_highlight_js`.
_SWEEP_HIGHLIGHT_JS: str = (_JS_DIR / "sweep_highlight.js").read_text()

#: Client-side multi-sweep hover readout.  Injected via ``rx.call_script()``
#: after every figure render in multi-sweep mode, next to the sweep-highlight
#: module.  It has no placeholder tokens.
_HOVER_READOUT_JS: str = (_JS_DIR / "hover_readout.js").read_text()

#: Client-side fetch-and-swap for side-channel figure delivery.  Placeholder
#: tokens (``/*API_URL*/``, ``/*TOKEN*/``, ``/*DARK_AXIS_STYLE*/``,
#: ``/*PLOT_CONFIG*/``, ``/*POST_JS*/``) are substituted per call in
#: :func:`_render_fetch_figure_js`.
_FETCH_FIGURE_JS: str = (_JS_DIR / "fetch_figure.js").read_text()

#: Client-side add or removal of stored reference traces on the plotted
#: figure.  Placeholder tokens (``/*API_URL*/``, ``/*TOKEN*/``,
#: ``/*RESTORE_HIGHLIGHT*/``, ``/*POST_JS*/``) are substituted per call in
#: :func:`_render_stored_traces_js`.
_STORED_TRACES_JS: str = (_JS_DIR / "stored_traces.js").read_text()


#: JS expression for the sweep the browser has selected, or ``-1``.  It is
#: evaluated inside the sweep-highlight module, where ``S`` is the persistent
#: ``window._psSweep`` state.
_CLIENT_SELECTED_SWEEP_JS = (
    "(typeof S.selectedSweep === 'number' ? S.selectedSweep : -1)"
)


def _render_sweep_highlight_js(selected_sweep: int | None) -> str:
    """Return the sweep-highlight JS with styling constants substituted.

    Args:
        selected_sweep: Index of the sweep to seed as initially selected
            (``-1`` = none), substituted into ``/*SELECTED_SWEEP*/``; or
            ``None`` to keep the sweep the browser has selected, for a set-up
            that follows a change to a figure already shown.

    Returns:
        A self-executing JS function string ready for ``rx.call_script``.
    """
    return (
        _SWEEP_HIGHLIGHT_JS.replace(
            "/*DIM_OPACITY*/", str(constants.HIGHLIGHT_DIM_OPACITY)
        )
        .replace("/*HOVER_WIDTH*/", str(constants.HIGHLIGHT_HOVER_WIDTH))
        .replace("/*DIM_WIDTH*/", str(constants.HIGHLIGHT_DIM_WIDTH))
        .replace(
            "/*SELECTED_SWEEP*/",
            _CLIENT_SELECTED_SWEEP_JS
            if selected_sweep is None
            else str(selected_sweep),
        )
    )


def _render_fetch_figure_js(token: str, post_js: str, api_url: str) -> str:
    """Return the fetch-and-swap JS with all placeholder tokens substituted.

    Args:
        token: UUID hex token identifying the figure in the side-channel
            store.
        post_js: Inline JS to run after the swap completes (typically a
            visibility re-apply, optionally followed by a hover-mode tweak
            and the sweep-highlight wiring).
        api_url: Base URL for the figure-fetch endpoint, with any trailing
            slash already stripped.

    Returns:
        A self-contained JS string ready for ``rx.call_script``.
    """
    return (
        _FETCH_FIGURE_JS.replace("/*API_URL*/", api_url)
        .replace("/*TOKEN*/", token)
        .replace("/*DARK_AXIS_STYLE*/", json.dumps(constants.DARK_AXIS_STYLE))
        .replace("/*PLOT_CONFIG*/", json.dumps(constants.PLOT_CONFIG))
        .replace("/*POST_JS*/", post_js)
    )


def _render_stored_traces_js(
    token: str, post_js: str, api_url: str, restore_highlight: bool
) -> str:
    """Return the stored-traces JS with all placeholder tokens substituted.

    The script adds the traces stored under *token* to the plotted figure,
    or, when *token* is empty, removes every stored trace from it.

    Args:
        token: UUID hex token identifying a trace-only payload in the
            side-channel store, or ``""`` to remove the stored traces.
        post_js: Inline JS to run after the traces change (typically a legend
            restyle, optionally followed by the sweep-highlight wiring).
        api_url: Base URL for the figure-fetch endpoint, with any trailing
            slash already stripped.
        restore_highlight: Whether to restore the sweep highlight's recorded
            trace styles before the change; ``True`` for a multi-sweep
            figure.

    Returns:
        A self-contained JS string ready for ``rx.call_script``.
    """
    return (
        _STORED_TRACES_JS.replace("/*API_URL*/", api_url)
        .replace("/*TOKEN*/", token)
        .replace("/*RESTORE_HIGHLIGHT*/", "true" if restore_highlight else "false")
        .replace("/*POST_JS*/", post_js)
    )
