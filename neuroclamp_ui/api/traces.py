"""In-process figure store and Starlette route for side-channel trace delivery.

Trace data is serialized to JSON once (server-side) and served over a plain
HTTP GET rather than through the Reflex WebSocket state delta.  An entry is
either a whole figure (:func:`put`) or only a list of traces to add to the
figure already in the browser (:func:`put_traces`), such as a stored
reference trace.  This avoids
Reflex JSON-encoding millions of floats inside ``async with self`` and
reduces the state-flush time from ~6 s to sub-100 ms.

Each session keeps its newest ``_MAX_PER_SESSION`` entries, and the store as a
whole is bounded in size (see :mod:`neuroclamp_ui.api._store`).  CA1
Steady-State Inactivation, among the largest preset figures, is ~27 MB
(trace values are float32 and time is sent as ``x0``/``dx``).

Deployment constraints:

* **Single backend worker only.** ``_STORE`` is local to the process.
  Running multiple Reflex / ASGI workers (e.g. ``--workers N > 1`` under
  gunicorn/uvicorn) will route the producer ``put()`` and the consumer HTTP
  ``GET`` to different processes, and the browser will receive a 404 for every
  figure fetch.  This module assumes a single-worker deployment.
* **No authentication on /api/figure/{token}.** The uuid4 token is the only
  capability; anyone who can reach the backend and guess a 122-bit token can
  read that figure.  Adequate for local/dev use; a shared deployment
  would need a per-session auth cookie gate in ``_handle_figure``.
"""

import asyncio
import base64
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from plotly.utils import PlotlyJSONEncoder
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from neuroclamp_ui.api._store import SessionStore

_MAX_PER_SESSION = 4


@dataclass(frozen=True)
class _Figure:
    """A stored payload.

    Attributes:
        payload: The encoded JSON document.
        fetched: Set once a browser has requested the payload.
    """

    payload: bytes
    fetched: asyncio.Event = field(default_factory=asyncio.Event)


_STORE: SessionStore[_Figure] = SessionStore(max_per_session=_MAX_PER_SESSION)


class _SinglePassEncoder(PlotlyJSONEncoder):
    """Plotly's JSON encoder without its strict-JSON second pass.

    ``PlotlyJSONEncoder.encode`` searches its output for the substrings
    ``NaN`` and ``Infinity`` and, on a match, decodes and re-encodes the whole
    document to replace non-finite floats with ``null``.  Plotly ships numpy
    arrays as base64 (``bdata``), and large base64 strings almost always
    contain ``NaN`` by chance, so every large figure pays for that second
    pass.  This encoder keeps Plotly's ``default()`` (numpy, dates, graph
    objects) and encodes once; :func:`_encode_dict` runs it with
    ``allow_nan=False`` so non-finite floats still never reach the output.
    """

    def encode(self, o: object) -> str:
        """Encode *o* in a single pass.

        Args:
            o: The object to encode.

        Returns:
            The JSON document.
        """
        return json.JSONEncoder.encode(self, o)


# plotly.js typed-array codes of the float dtypes that trace values use.
_TYPED_ARRAY_CODES: dict[np.dtype, str] = {
    np.dtype(np.float32): "f4",
    np.dtype(np.float64): "f8",
}


def _typed_array(value: np.ndarray) -> dict[str, str] | np.ndarray:
    """Return *value* as a plotly.js typed-array spec when it is one.

    A non-empty 1-D float32 or float64 array becomes
    ``{"dtype": "f4" | "f8", "bdata": <base64>}``, the form plotly.js decodes
    into a typed array and the form ``go.Figure.to_dict`` produces for the
    same array.  Non-finite values travel inside the base64 data, so they
    never reach the JSON text.  Any other array is returned unchanged, and
    the encoder writes it as a JSON list.

    Args:
        value: A trace property value.

    Returns:
        The typed-array spec, or *value* itself.
    """
    code = _TYPED_ARRAY_CODES.get(value.dtype)
    if code is None or value.ndim != 1 or value.size == 0:
        return value
    data = base64.b64encode(np.ascontiguousarray(value)).decode("ascii")
    return {"dtype": code, "bdata": data}


def _encode_dict(fig_dict: dict[str, Any]) -> bytes:
    """Serialize a figure dict to compact, strict JSON bytes.

    Numpy arrays held directly as trace properties (``x``, ``y``) are sent as
    base64 typed arrays (see :func:`_typed_array`).  Other numpy arrays, such
    as nested ones (``marker.color``) or integer arrays, are sent as JSON
    lists, which plotly.js reads the same way but which are larger than the
    typed arrays ``go.Figure.to_dict`` would give for them.  Trace ``uid`` values are
    dropped, as ``fig.to_json()`` does.  The output is plain JSON for an
    ``application/json`` response, so the HTML-safety escaping that
    ``fig.to_json()`` applies (``/``, ``<``, ``>``) is not needed; skipping it
    also keeps base64 trace data noticeably smaller, since ``/`` is one of its
    characters.  A dict holding a non-finite float outside its numpy arrays is
    encoded again with ``PlotlyJSONEncoder``, which writes ``null`` for it.

    Args:
        fig_dict: A figure dict whose trace values are numpy arrays or
            typed-array specs (as ``go.Figure.to_dict`` returns them), or the
            part of one to send.  It is not modified.

    Returns:
        The UTF-8 encoded JSON document.
    """
    doc = dict(fig_dict)
    if "data" in doc:
        doc["data"] = [
            {
                key: _typed_array(value) if isinstance(value, np.ndarray) else value
                for key, value in trace.items()
                if key != "uid"
            }
            for trace in doc["data"]
        ]
    try:
        text = json.dumps(
            doc,
            cls=_SinglePassEncoder,
            allow_nan=False,
            separators=(",", ":"),
        )
    except ValueError:
        text = json.dumps(doc, cls=PlotlyJSONEncoder, separators=(",", ":"))
    return text.encode()


def _store(token: str, payload: bytes, session: str) -> None:
    """Store *payload* under *token* for *session*.

    Args:
        token: Short opaque identifier (uuid4 hex) generated by the caller.
        payload: The encoded JSON document.
        session: Client token of the session that will fetch it.
    """
    _STORE.put(token, _Figure(payload), session=session, size=len(payload))


def put(token: str, fig: dict[str, Any], *, session: str) -> None:
    """Serialize *fig* to JSON bytes and store it under *token*.

    The session's oldest entry is evicted when it holds more than
    ``_MAX_PER_SESSION``.

    Args:
        token: Short opaque identifier (uuid4 hex) generated by the caller.
        fig: Plotly figure dict to serialize (see :func:`_encode_dict`).
        session: Client token of the session that will fetch the figure.
    """
    _store(token, _encode_dict(fig), session)


def put_traces(token: str, traces: list[dict[str, Any]], *, session: str) -> None:
    """Serialize *traces* as ``{"data": [...]}`` and store them under *token*.

    The payload carries no layout: the traces are added to the figure the
    browser already shows, whose layout stays as it is.  Values are encoded
    as in :func:`put`, and the entry counts against the same bounds.

    Args:
        token: Short opaque identifier (uuid4 hex) generated by the caller.
        traces: The trace dicts to send.
        session: Client token of the session that will fetch the traces.
    """
    _store(token, _encode_dict({"data": traces}), session)


def get_bytes(token: str) -> bytes:
    """Return the raw JSON bytes for *token*.

    Args:
        token: Token previously passed to :func:`put` or :func:`put_traces`.

    Returns:
        The JSON-encoded figure or traces bytes as stored.

    Raises:
        KeyError: When *token* is not present in the store.
    """
    return _STORE[token].payload


async def wait_fetched(token: str, timeout_s: float) -> bool:
    """Wait until a browser requests the payload stored under *token*.

    Must run on the event loop that serves :data:`starlette_app`, because
    ``asyncio.Event`` is not thread-safe.  An evicted token can no longer be
    fetched, but still takes the whole timeout, so a caller that paces itself
    with this function never runs unpaced.

    Args:
        token: Token previously passed to :func:`put` or :func:`put_traces`.
        timeout_s: How long to wait, in seconds.

    Returns:
        Whether the payload was requested before the timeout.
    """
    entry = _STORE.get(token)
    if entry is None:
        await asyncio.sleep(timeout_s)
        return False
    try:
        await asyncio.wait_for(entry.fetched.wait(), timeout_s)
    except TimeoutError:
        return False
    return True


async def _handle_figure(request: Request) -> Response:
    """Handle GET /api/figure/{token}.

    Args:
        request: Incoming Starlette request with ``token`` path param.

    Returns:
        HTTP 200 with JSON payload, or 404 when the token is unknown.
    """
    token = request.path_params["token"]
    try:
        figure = _STORE[token]
    except KeyError:
        return Response(content=b"figure token not found", status_code=404)
    figure.fetched.set()
    return Response(content=figure.payload, media_type="application/json")


#: Starlette sub-application to mount via ``rx.App(api_transformer=...)``.
starlette_app = Starlette(
    routes=[Route("/api/figure/{token}", _handle_figure)],
)
