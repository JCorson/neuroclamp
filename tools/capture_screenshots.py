"""Capture application-documentation screenshots of the running web UI.

Drives the live Reflex app with a headless browser and writes PNGs into
``neuroclamp_ui/help_content/screenshots/``. The app copies them into
``assets/screenshots/`` when it starts, and Reflex serves them at
``/screenshots/...`` for the in-app ``/help`` pages. Restart the app to see
new captures.

Usage:
    1. Start the app in production mode in one terminal:
       ``uv run reflex run --env prod``
    2. In another, run this script:
       ``uv run --frozen --group browser python tools/capture_screenshots.py``

Production mode is recommended: the dev server's hot-reloader can restart the
backend worker mid-run and drop the in-flight simulation. The target URL
defaults to ``http://localhost:3000`` and can be overridden with the
``NEUROCLAMP_URL`` environment variable.

Each capture is checked before it is written: the protocol preset dropdown
must show the expected preset and the trace plot must hold the expected number
of voltage sweeps. When a check fails, the script raises instead of writing
an image of the wrong protocol.
"""

import os
import pathlib
import sys

from playwright.sync_api import (
    Page,
    sync_playwright,
)
from playwright.sync_api import (
    TimeoutError as PlaywrightTimeout,
)

BASE_URL = os.environ.get("NEUROCLAMP_URL", "http://localhost:3000")
OUTPUT_DIR = (
    pathlib.Path(__file__).resolve().parents[1]
    / "neuroclamp_ui"
    / "help_content"
    / "screenshots"
)

#: Element screenshots captured after a single-sweep action-potential run.
_ELEMENTS: list[tuple[str, str]] = [
    ("#ps-neuron-panel", "neuron-panel.png"),
    ("#ps-protocol-panel", "protocol-panel.png"),
    ("#ps-trace-plot", "trace-plot.png"),
    ("#ps-sweep-manager", "sweep-manager.png"),
    ("#ps-analysis-sidebar", "analysis.png"),
]

#: Protocol preset the app loads by default, and the one for the multi-sweep shot.
_AP_PRESET = "Action Potential"
_FI_PRESET = "F-I Curve"

#: Number of voltage sweeps the F-I Curve preset plots (0 to 20 in 2.5 steps).
_FI_SWEEPS = 9

#: JS summary of the rendered trace plot, or null before it renders.
#:
#: Plotly.react() adds the ``js-plotly-plot`` class to the target div itself
#: (``#ps-trace-plot``), not to a descendant, so the element is checked
#: directly. ``sweeps`` counts the visible traces on the voltage subplot (axes
#: ``x``/``y``), one per sweep; ``lengths`` lists every trace's sample count
#: and ``xmax`` is the end of the time axis, so two renders of the same
#: protocol give equal summaries and different protocols almost never do.
_PLOT_SUMMARY_JS = """() => {
  const e = document.querySelector('#ps-trace-plot');
  const g = e && (e.classList.contains('js-plotly-plot')
    ? e : e.querySelector('.js-plotly-plot'));
  if (!g || !g._fullData || !g._fullLayout) return null;
  const v = g._fullData.filter(d => d.xaxis === 'x' && d.yaxis === 'y'
    && d.visible === true);
  const xa = g._fullLayout.xaxis;
  return {
    sweeps: v.length,
    lengths: g._fullData.map(d => d._length || 0),
    xmax: xa && xa.range ? xa.range[1] : null,
  };
}"""


def _plot_summary(page: Page) -> dict | None:
    """Summarize the trace plot currently rendered in the page.

    Args:
        page: The Playwright page driving the app.

    Returns:
        A dict with ``sweeps`` (voltage traces), ``lengths`` (samples per
        trace) and ``xmax`` (end of the time axis), or ``None`` when no plot
        is rendered.
    """
    return page.evaluate(_PLOT_SUMMARY_JS)


def _active_preset(page: Page) -> str:
    """Return the protocol preset the Experiment panel dropdown shows.

    Args:
        page: The Playwright page driving the app.

    Returns:
        The dropdown's visible text, stripped of surrounding whitespace.
    """
    combo = page.locator("#ps-protocol-panel").get_by_role("combobox").first
    return combo.inner_text().strip()


def _require_preset(page: Page, name: str) -> None:
    """Raise unless the Experiment panel dropdown shows ``name``.

    A dev server's hot-reloader can restart the backend mid-run, which resets
    the app to its default preset; checking the dropdown catches that as well
    as a selection that never took effect.

    Args:
        page: The Playwright page driving the app.
        name: The preset label that must be active.

    Raises:
        RuntimeError: If another preset is shown.
    """
    shown = _active_preset(page)
    if shown != name:
        raise RuntimeError(
            f"protocol preset is {shown!r}, expected {name!r}"
            " (did the backend restart and reset the app?)"
        )


def _run_and_wait(page: Page, preset: str, sweeps: int) -> dict:
    """Click Run and wait for a plot of ``sweeps`` voltage sweeps to render.

    Retries the click because an early click can land before the Reflex
    websocket has connected (the handler is not yet wired, so the event is
    dropped). While a run is in flight the Run button is replaced by a spinner,
    so a missing button just means we wait.

    The wait requires a plot that differs from the one on screen before the
    click and has exactly ``sweeps`` voltage traces, so neither the previous
    run's plot nor an intermediate render of another protocol satisfies it.
    The plot must then hold still for a moment before it is accepted.

    Args:
        page: The Playwright page driving the app.
        preset: The protocol preset that must be active for the run.
        sweeps: The number of voltage sweeps the run must plot.

    Returns:
        The summary of the rendered plot, as from ``_plot_summary``.

    Raises:
        RuntimeError: If the preset is not active, or the expected plot never
            renders after several attempts.
    """
    _require_preset(page, preset)
    before = _plot_summary(page)
    ready = (
        "([before, sweeps]) => {"
        f" const s = ({_PLOT_SUMMARY_JS})();"
        " return s !== null && s.sweeps === sweeps"
        " && JSON.stringify(s) !== JSON.stringify(before); }"
    )
    for _ in range(5):
        run_btn = page.get_by_role("button", name="Run", exact=True)
        if run_btn.count() > 0 and run_btn.first.is_visible():
            run_btn.first.click()
        try:
            page.wait_for_function(ready, arg=[before, sweeps], timeout=15_000)
        except PlaywrightTimeout:
            _require_preset(page, preset)
            continue
        summary = _plot_summary(page)
        page.wait_for_timeout(1_500)
        if _plot_summary(page) == summary:
            _require_preset(page, preset)
            return summary
    raise RuntimeError(
        f"{preset} run did not plot {sweeps} voltage sweep(s) after multiple"
        f" Run attempts; last plot: {_plot_summary(page)}"
    )


def _select_protocol_preset(page: Page, name: str) -> None:
    """Choose a protocol preset from the Experiment panel dropdown.

    Args:
        page: The Playwright page driving the app.
        name: The exact preset label to select (e.g. ``"F-I Curve"``).

    Raises:
        RuntimeError: If the dropdown does not show ``name`` afterward.
    """
    page.locator("#ps-protocol-panel").get_by_role("combobox").first.click()
    page.get_by_role("option", name=name, exact=True).click()
    for _ in range(20):
        if _active_preset(page) == name:
            break
        page.wait_for_timeout(250)
    _require_preset(page, name)
    # Loading a preset purges the plot; wait for that so the next run's
    # baseline is the empty plot rather than the previous protocol's.
    page.wait_for_function(f"() => ({_PLOT_SUMMARY_JS})() === null", timeout=10_000)


def _write_checked(
    page: Page, selector: str | None, filename: str, preset: str, summary: dict
) -> None:
    """Screenshot an element, then write it only if the plot is unchanged.

    The image is taken into memory first and written only after the preset and
    the plot summary are confirmed to match what the run produced, so a
    re-render or backend reset during the capture raises instead of leaving a
    wrong image on disk.

    Args:
        page: The Playwright page driving the app.
        selector: CSS selector of the element to capture, or ``None`` for the
            whole viewport.
        filename: Output file name inside ``OUTPUT_DIR``.
        preset: The protocol preset that must still be active.
        summary: The plot summary ``_run_and_wait`` returned for the run.

    Raises:
        RuntimeError: If the preset or the plot changed during the capture.
    """
    if selector is None:
        image = page.screenshot()
    else:
        image = page.locator(selector).screenshot()
    _require_preset(page, preset)
    after = _plot_summary(page)
    if after != summary:
        raise RuntimeError(
            f"trace plot changed while capturing {filename}: {summary} -> {after}"
        )
    (OUTPUT_DIR / filename).write_bytes(image)
    print(f"  wrote {filename}")


def _capture(page: Page) -> None:
    """Capture the full screenshot set into ``OUTPUT_DIR``.

    Args:
        page: The Playwright page driving the app.

    Raises:
        RuntimeError: If a capture would not show the expected protocol.
    """
    # Track the Reflex backend event socket so we do not click before it is
    # connected (an early click would be dropped, and the run never starts).
    event_socket_open = []
    page.on(
        "websocket",
        lambda ws: event_socket_open.append(ws.url) if "/_event/" in ws.url else None,
    )

    page.goto(BASE_URL, wait_until="networkidle")
    page.locator("#ps-sidebar").wait_for(state="visible", timeout=30_000)
    for _ in range(60):
        if event_socket_open:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(2_500)  # let the socket.io handshake settle
    # Production builds show a fixed Reflex badge that overlaps the analysis panel.
    page.add_style_tag(
        content='a[aria-label="Built with Reflex"] { display: none !important; }'
    )

    # Default load is the squid axon + Action Potential preset.
    summary = _run_and_wait(page, _AP_PRESET, sweeps=1)
    _write_checked(page, None, "overview.png", _AP_PRESET, summary)
    for selector, filename in _ELEMENTS:
        _write_checked(page, selector, filename, _AP_PRESET, summary)

    # A multi-sweep example for the trace-plot section.
    _select_protocol_preset(page, _FI_PRESET)
    summary = _run_and_wait(page, _FI_PRESET, sweeps=_FI_SWEEPS)
    _write_checked(page, "#ps-trace-plot", "fi-curve.png", _FI_PRESET, summary)


def main() -> int:
    """Capture all documentation screenshots.

    Returns:
        Process exit code (0 on success).
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Capturing screenshots from {BASE_URL} into {OUTPUT_DIR}")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1500, "height": 950},
            device_scale_factor=2,
            color_scheme="light",
        )
        page = context.new_page()
        try:
            _capture(page)
        finally:
            context.close()
            browser.close()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
