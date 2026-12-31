"""Smoke-test a running instance of the web UI in a headless browser.

Checks that the app works end to end, not just that it serves pages: the
browser connects to the Reflex backend, a simulation runs and its trace plot
renders (which exercises the figure-fetch API) even though that run shows no
analysis chart, Export CSV returns a CSV (which exercises the export API), on a
multi-sweep protocol hovering the plot shows the compact hover readout beside
the cursor, and continuous mode keeps drawing over a slow connection while
another page runs a simulation. Both APIs are reached through the app's
configured backend URL, so a wrong ``REFLEX_API_URL`` fails here.

CI runs this against the Docker image and against ``neuroclamp ui`` started
from the built wheel; it works against any running app.

Usage:
    1. Start the app, e.g. ``docker run --rm -p 3000:3000 neuroclamp``.
    2. ``uv run --frozen --group browser python tools/smoke_test.py``

The target URL defaults to ``http://localhost:3000`` and can be overridden with
the ``NEUROCLAMP_URL`` environment variable. Exits non-zero on the first failed
check.
"""

import os
import sys

from playwright.sync_api import Browser, Page, Response, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

BASE_URL = os.environ.get("NEUROCLAMP_URL", "http://localhost:3000")

#: JS expression for the rendered Plotly graph div, or null before the first
#: render. Plotly.react() adds ``js-plotly-plot`` to ``#ps-trace-plot`` itself.
_GRAPH_DIV = (
    "(() => { const e = document.querySelector('#ps-trace-plot');"
    " return e && (e.classList.contains('js-plotly-plot')"
    " ? e : e.querySelector('.js-plotly-plot')); })()"
)

#: JS predicate: the trace plot holds at least one trace with samples. Plotly
#: serializes numpy arrays as ``{dtype, bdata}`` (base64) objects, which
#: ``graphDiv.data`` keeps as-is, so accept either encoding. Evenly spaced time
#: is sent as ``x0``/``dx`` with no ``x`` array, so check ``y``.
_TRACE_HAS_DATA = (
    f"() => {{ const g = {_GRAPH_DIV};"
    " return !!(g && g.data && g.data.some(d => d.y"
    " && (d.y.length > 0 || (d.y.bdata && d.y.bdata.length > 0)))); }"
)

#: JS that summarizes the trace plot's state for a failure message.
_DESCRIBE_PLOT = (
    f"() => {{ const g = {_GRAPH_DIV};"
    " if (!g) return 'no rendered Plotly graph in #ps-trace-plot';"
    " return JSON.stringify((g.data || []).map(d => ({type: d.type,"
    " y: d.y ? Object.keys(d.y).slice(0, 3) : null}))); }"
)


#: JS predicate: the trace plot shows a multi-sweep result (traces from more
#: than one sweep, identified by ``meta.sweep``) and the hover readout has
#: attached its listeners, which happens only after ``Plotly.react`` resolves.
_MULTI_SWEEP_RENDERED = (
    f"() => {{ const g = {_GRAPH_DIV};"
    " return !!(g && g.data && g.data.some(d => d.meta && d.meta.sweep > 0)"
    " && window._psReadout && window._psReadout._cleanup); }"
)

#: JS returning the page coordinates of the center of the response subplot and
#: the number of sweeps, from Plotly's computed layout.
_RESPONSE_CENTER = (
    f"() => {{ const g = {_GRAPH_DIV}; const r = g.getBoundingClientRect();"
    " const fl = g._fullLayout; const xa = fl.xaxis, ya = fl.yaxis;"
    " const sweeps = new Set(g.data.filter(d => d.meta && d.meta.sweep >= 0)"
    ".map(d => d.meta.sweep));"
    " return {x: r.left + xa._offset + xa._length / 2,"
    " y: r.top + ya._offset + ya._length / 2,"
    " plotWidth: xa._length, sweeps: sweeps.size}; }"
)

#: Id of the multi-sweep hover readout box (``constants.HOVER_READOUT_ID``).
_READOUT = "#ps-hover-readout"

#: Script that holds back each figure request by 150 ms, as a slow connection
#: would. It runs in the page because a delay in a Playwright route handler
#: would block this script too.
_DELAY_FIGURE_FETCH = """
const realFetch = window.fetch;
window.fetch = async (...args) => {
  const url = args[0] instanceof Request ? args[0].url : String(args[0]);
  if (url.includes("/api/figure/")) await new Promise((r) => setTimeout(r, 150));
  return realFetch(...args);
};
"""


class SmokeTestError(Exception):
    """A smoke-test check failed."""


def _connect(page: Page) -> None:
    """Load the app and wait for the browser to connect to the backend.

    Args:
        page: The Playwright page driving the app.

    Raises:
        SmokeTestError: If the sidebar never renders or the Reflex event
            websocket never opens.
    """
    try:
        with page.expect_websocket(
            lambda ws: "/_event/" in ws.url, timeout=30_000
        ) as socket:
            page.goto(BASE_URL, wait_until="networkidle")
        page.locator("#ps-sidebar").wait_for(state="visible", timeout=30_000)
    except PlaywrightTimeout as exc:
        raise SmokeTestError(
            "the page did not connect to the backend; if the app is published "
            "on a different host port, set REFLEX_API_URL"
        ) from exc
    print(f"ok: page loaded and connected to {socket.value.url}")


def _select_protocol_preset(page: Page, name: str) -> None:
    """Choose a protocol preset and wait for the Experiment panel to show it.

    Retries the selection, because one that lands before the socket.io
    handshake completes is dropped.

    Args:
        page: The Playwright page driving the app.
        name: The exact preset label to select.

    Raises:
        SmokeTestError: If the dropdown never shows ``name``.
    """
    combo = page.locator("#ps-protocol-panel").get_by_role("combobox").first
    for _ in range(3):
        combo.click()
        page.get_by_role("option", name=name, exact=True).click()
        try:
            combo.filter(has_text=name).wait_for(state="visible", timeout=5_000)
        except PlaywrightTimeout:
            continue
        return
    raise SmokeTestError(
        f"selected the {name} preset, but the dropdown shows "
        f"{combo.inner_text().strip()!r}"
    )


def _run_simulation(page: Page) -> None:
    """Click Run and wait for the trace plot to show simulated data.

    Retries the click, because a click that lands before the socket.io
    handshake completes is dropped.

    Args:
        page: The Playwright page driving the app.

    Raises:
        SmokeTestError: If the trace never renders.
    """
    for _ in range(3):
        run_btn = page.get_by_role("button", name="Run", exact=True)
        if run_btn.count() > 0 and run_btn.first.is_visible():
            run_btn.first.click()
        try:
            page.wait_for_function(_TRACE_HAS_DATA, timeout=20_000)
        except PlaywrightTimeout:
            continue
        print("ok: simulation ran and the trace plot rendered")
        return
    raise SmokeTestError(
        "the trace plot did not render after clicking Run; plot state: "
        f"{page.evaluate(_DESCRIBE_PLOT)}"
    )


def _export_csv(page: Page) -> None:
    """Click Export CSV and check that the export API returns a CSV file.

    Args:
        page: The Playwright page driving the app.

    Raises:
        SmokeTestError: If the export request fails or returns no CSV rows.
    """
    try:
        with page.expect_response(
            lambda r: "/api/export/" in r.url, timeout=15_000
        ) as info:
            page.get_by_role("button", name="Export CSV").click()
    except PlaywrightTimeout as exc:
        raise SmokeTestError("Export CSV made no request to the export API") from exc
    response = info.value
    if response.status != 200:
        raise SmokeTestError(f"export API returned HTTP {response.status}")
    # The download response's body is not exposed to the page, so fetch the
    # same token again (exports are not consumed on read).
    # The export opens with ``# key: value`` metadata lines, then a header row
    # starting with ``time_ms``, then one row per sample.
    lines = page.request.get(response.url).text().strip().splitlines()
    rows = [line for line in lines if not line.startswith("#")]
    if len(rows) < 2 or not rows[0].startswith("time_ms,"):
        raise SmokeTestError(f"export is not a CSV with data rows: {rows[:2]!r}")
    print(f"ok: Export CSV returned {len(rows) - 1} data rows")


def _check_hover_readout(page: Page) -> None:
    """Hover a multi-sweep plot and check the compact readout beside the cursor.

    Runs the I-V Curve preset, moves the mouse to the center of the response
    subplot, and checks that the readout lists one row per sweep, stays small,
    leaves the cursor uncovered, and hides again when the mouse leaves.

    Args:
        page: The Playwright page driving the app.

    Raises:
        SmokeTestError: If the readout does not appear, has the wrong rows,
            covers the cursor, or does not hide.
    """
    _select_protocol_preset(page, "I-V Curve")
    page.get_by_role("button", name="Run", exact=True).first.click()
    try:
        page.wait_for_function(_MULTI_SWEEP_RENDERED, timeout=60_000)
    except PlaywrightTimeout as exc:
        raise SmokeTestError("the I-V Curve preset did not render sweeps") from exc
    target = page.evaluate(_RESPONSE_CENTER)
    # Several steps, so a mousemove still arrives if the first one is missed.
    page.mouse.move(target["x"] - 10, target["y"])
    page.mouse.move(target["x"], target["y"], steps=5)
    readout = page.locator(_READOUT)
    try:
        readout.wait_for(state="visible", timeout=5_000)
    except PlaywrightTimeout as exc:
        raise SmokeTestError("hovering the multi-sweep plot showed no readout") from exc
    rows = readout.locator("tr").count()
    if rows != target["sweeps"] + 1:
        raise SmokeTestError(
            f"readout has {rows} rows, expected a header and {target['sweeps']} sweeps"
        )
    box = readout.bounding_box()
    if box is None:
        raise SmokeTestError("the readout has no layout box")
    covers_cursor = (
        box["x"] <= target["x"] <= box["x"] + box["width"]
        and box["y"] <= target["y"] <= box["y"] + box["height"]
    )
    if covers_cursor:
        raise SmokeTestError("the readout covers the point under the cursor")
    if box["width"] > target["plotWidth"] / 2:
        raise SmokeTestError(
            f"the readout is {box['width']:.0f} px wide, over half the plot"
        )
    page.mouse.move(1, 1)
    try:
        readout.wait_for(state="hidden", timeout=5_000)
    except PlaywrightTimeout as exc:
        raise SmokeTestError("the readout stayed visible off the plot") from exc
    print(f"ok: hover readout listed {target['sweeps']} sweeps beside the cursor")


def _is_figure(response: Response) -> bool:
    """Return whether *response* answers a figure request.

    Args:
        response: A response the page received.

    Returns:
        True for a response of the figure API.
    """
    return "/api/figure/" in response.url


def _check_continuous(browser: Browser) -> None:
    """Run continuous mode on a slow page while another page runs a simulation.

    Each page has its own session. The slow page must draw and keep getting new
    figures, the other page must draw its run, and every figure that either one
    requests must still be there.

    Args:
        browser: The browser to open the pages in.

    Raises:
        SmokeTestError: If a page does not draw, the figures stop coming, a
            figure request fails, or Stop does not end the run.
    """
    slow, other = browser.new_page(), browser.new_page()
    slow.add_init_script(_DELAY_FIGURE_FETCH)
    failed: list[int] = []
    for page in (slow, other):
        page.on(
            "response",
            lambda r: failed.append(r.status) if _is_figure(r) and not r.ok else None,
        )
        _connect(page)
        _select_protocol_preset(page, "Subthreshold Response")
    slow.get_by_role("button", name="Continuous", exact=True).click()
    try:
        slow.wait_for_function(_TRACE_HAS_DATA, timeout=20_000)
        _run_simulation(other)
        for _ in range(3):
            slow.wait_for_event("response", _is_figure, timeout=10_000)
        slow.get_by_role("button", name="Stop", exact=True).click()
        slow.locator("button:enabled", has_text="Run").first.wait_for(timeout=10_000)
    except PlaywrightTimeout as exc:
        raise SmokeTestError(
            "continuous mode did not draw, keep updating and stop; plot state: "
            f"{slow.evaluate(_DESCRIBE_PLOT)}"
        ) from exc
    if failed:
        raise SmokeTestError(f"figure requests returned HTTP {failed}")
    print("ok: continuous mode kept drawing while another page ran a simulation")


def main() -> int:
    """Run every smoke-test check against ``BASE_URL``.

    Returns:
        Process exit code: 0 when all checks pass, 1 otherwise.
    """
    print(f"Smoke-testing {BASE_URL}")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            _connect(page)
            # The first run must show no analysis chart: those charts load
            # plotly.js too, so they would hide a trace plot that does not.
            _select_protocol_preset(page, "Subthreshold Response")
            _run_simulation(page)
            _export_csv(page)
            _check_hover_readout(page)
            _check_continuous(browser)
        except SmokeTestError as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            return 1
        finally:
            browser.close()
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
