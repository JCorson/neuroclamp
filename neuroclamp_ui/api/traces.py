"""In-process figure store and Starlette route for side-channel trace delivery.

Trace data is serialized to JSON once (server-side) and served over a plain
HTTP GET rather than through the Reflex WebSocket state delta.  An entry is
either a whole figure (:func:`put`) or only a list of traces to add to the
figure already in the browser (:func:`put_traces`), such as a stored
reference trace.  This avoids
Reflex JSON-encoding millions of floats inside ``async with self`` and
reduces the state-flush time from ~6 s to sub-100 ms.

The store is bounded to ``_MAX_TOKENS`` entries (FIFO eviction).  CA1
Steady-State Inactivation, among the largest preset figures, is ~15 MB
(trace values are float32 and time is sent as ``x0``/``dx``), so the RSS
ceiling is ~60 MB for the default of 4.

Deployment constraints:

* **Single backend worker only.** ``_STORE`` is a process-local ``OrderedDict``.
  Running multiple Reflex / ASGI workers (e.g. ``--workers N > 1`` under
  gunicorn/uvicorn) will route the producer ``put()`` and the consumer HTTP
  ``GET`` to different processes, and the browser will receive a 404 for every
  figure fetch.  This module assumes a single-worker dev or single-user
  deployment.
* **No authentication on /api/figure/{token}.** The uuid4 token is the only
  capability; anyone who can reach the backend and guess a 122-bit token can
  read the latest figure.  Adequate for local/dev use; a shared deployment
  would need a per-session auth cookie gate in ``_handle_figure``.
"""

import base64
import json
import threading
from collections import OrderedDict
from typing import Any

import numpy as np
from plotly import graph_objects as go
from plotly.utils import PlotlyJSONEncoder
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

_MAX_TOKENS = 4

# Keys are bare token strings (uuid4 hex).  Single-user dev deployment only;
# multi-session isolation would key on (client_token, sim_token).
_STORE: OrderedDict[str, bytes] = OrderedDict()
_LOCK = threading.Lock()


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
    base64 typed arrays (see :func:`_typed_array`).  Trace ``uid`` values are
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


def _encode_figure(fig: go.Figure) -> bytes:
    """Serialize *fig* to compact, strict JSON bytes (see :func:`_encode_dict`).

    Args:
        fig: Plotly figure to serialize.

    Returns:
        The UTF-8 encoded JSON document.
    """
    return _encode_dict(fig.to_dict())


def _store(token: str, payload: bytes) -> None:
    """Store *payload* under *token*, evicting the oldest entries over the bound.

    Args:
        token: Short opaque identifier (uuid4 hex) generated by the caller.
        payload: The encoded JSON document.
    """
    with _LOCK:
        _STORE[token] = payload
        while len(_STORE) > _MAX_TOKENS:
            _STORE.popitem(last=False)


def put(token: str, fig: go.Figure) -> None:
    """Serialize *fig* to JSON bytes and store it under *token*.

    Serialization happens outside the lock because encoding is the expensive
    step.  The lock is held only for the dict mutation.
    Evicts the oldest entry when the store exceeds ``_MAX_TOKENS``.

    Args:
        token: Short opaque identifier (uuid4 hex) generated by the caller.
        fig: Plotly figure to serialize.
    """
    _store(token, _encode_figure(fig))


def put_traces(token: str, traces: list[go.Scattergl]) -> None:
    """Serialize *traces* as ``{"data": [...]}`` and store them under *token*.

    The payload carries no layout: the traces are added to the figure the
    browser already shows, whose layout stays as it is.  Values are encoded
    as in :func:`put`, and the entry shares the store's bound and eviction.

    Args:
        token: Short opaque identifier (uuid4 hex) generated by the caller.
        traces: The traces to send.
    """
    data = go.Figure(data=traces).to_dict()["data"]
    _store(token, _encode_dict({"data": data}))


def get_bytes(token: str) -> bytes:
    """Return the raw JSON bytes for *token*.

    Args:
        token: Token previously passed to :func:`put` or :func:`put_traces`.

    Returns:
        The JSON-encoded figure or traces bytes as stored.

    Raises:
        KeyError: When *token* is not present in the store.
    """
    with _LOCK:
        return _STORE[token]


async def _handle_figure(request: Request) -> Response:
    """Handle GET /api/figure/{token}.

    Args:
        request: Incoming Starlette request with ``token`` path param.

    Returns:
        HTTP 200 with JSON payload, or 404 when the token is unknown.
    """
    token = request.path_params["token"]
    try:
        data = get_bytes(token)
    except KeyError:
        return Response(content=b"figure token not found", status_code=404)
    return Response(content=data, media_type="application/json")


#: Starlette sub-application to mount via ``rx.App(api_transformer=...)``.
starlette_app = Starlette(
    routes=[Route("/api/figure/{token}", _handle_figure)],
)
