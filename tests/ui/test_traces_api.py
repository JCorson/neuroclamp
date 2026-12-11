"""Tests for the side-channel figure store (neuroclamp_ui/api/traces.py)."""

import base64
import json

import numpy as np
import pytest

pytest.importorskip("plotly")
pytest.importorskip("starlette")

import plotly.graph_objects as go  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from neuroclamp.constants import CURRENT_CLAMP  # noqa: E402
from neuroclamp_ui.api import traces  # noqa: E402
from neuroclamp_ui.api.traces import (  # noqa: E402
    get_bytes,
    put,
    put_traces,
    starlette_app,
)
from neuroclamp_ui.plotting import (  # noqa: E402
    TraceVisibility,
    build_figure,
    build_stored_traces,
)
from neuroclamp_ui.sweep import Sweep  # noqa: E402


def _make_fig(n_traces: int = 2, n_pts: int = 10) -> go.Figure:
    """Return a small test figure with *n_traces* Scattergl traces.

    Args:
        n_traces: Number of Scattergl traces to add.
        n_pts: Number of data points per trace.

    Returns:
        A ``go.Figure`` suitable for round-trip serialization tests.
    """
    fig = go.Figure()
    for i in range(n_traces):
        x = list(np.linspace(0, 1, n_pts))
        y = list(np.sin(np.array(x) + i))
        fig.add_trace(go.Scattergl(x=x, y=y, name=f"trace-{i}"))
    return fig


@pytest.fixture(autouse=True)
def _clear_store():
    """Reset the side-channel figure store to empty before each test."""
    traces._STORE.clear()


# ---------------------------------------------------------------------------
# put / get_bytes and FIFO eviction
# ---------------------------------------------------------------------------


def test_put_and_get_round_trip() -> None:
    """Put then get_bytes returns valid JSON-encoded figure dict."""
    fig = _make_fig()
    put("tok1", fig)
    raw = get_bytes("tok1")
    decoded = json.loads(raw)
    assert "data" in decoded
    assert len(decoded["data"]) == 2


def test_trace_values_preserved() -> None:
    """Float values in the stored figure match the original sweep arrays."""
    fig = _make_fig(n_traces=1, n_pts=5)
    original_x = list(fig.data[0].x)
    put("tok-vals", fig)
    decoded = json.loads(get_bytes("tok-vals"))
    stored_x = decoded["data"][0]["x"]
    assert stored_x == pytest.approx(original_x)


def test_missing_token_raises() -> None:
    """get_bytes raises KeyError for an unknown token."""
    with pytest.raises(KeyError):
        get_bytes("no-such-token")


def test_fifo_eviction() -> None:
    """Inserting more than _MAX_TOKENS entries evicts the oldest."""
    max_t = traces._MAX_TOKENS
    fig = _make_fig()
    tokens = [f"t{i}" for i in range(max_t + 1)]
    for tok in tokens:
        put(tok, fig)
    assert len(traces._STORE) == max_t
    assert tokens[0] not in traces._STORE
    for tok in tokens[1:]:
        assert tok in traces._STORE


# ---------------------------------------------------------------------------
# Starlette HTTP route
# ---------------------------------------------------------------------------


def test_route_200_for_known_token() -> None:
    """GET /api/figure/{token} returns 200 with JSON body for a known token."""
    put("tok-http", _make_fig())
    client = TestClient(starlette_app)
    resp = client.get("/api/figure/tok-http")
    assert resp.status_code == 200
    body = resp.json()
    assert "data" in body


def test_route_404_for_unknown_token() -> None:
    """GET /api/figure/{token} returns 404 when the token is absent."""
    client = TestClient(starlette_app)
    resp = client.get("/api/figure/nonexistent")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def _strict_loads(raw: bytes) -> dict:
    """Parse *raw* as strict JSON, rejecting NaN and Infinity literals.

    Args:
        raw: The JSON bytes to parse.

    Returns:
        The decoded document.
    """

    def _reject(token: str) -> None:
        """Raise for a non-standard JSON constant.

        Args:
            token: The constant name (``NaN``, ``Infinity`` or ``-Infinity``).

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"non-strict JSON constant {token}")

    return json.loads(raw, parse_constant=_reject)


def _decode_array(value: dict | list) -> np.ndarray:
    """Decode a Plotly typed-array dict (``dtype`` + base64 ``bdata``).

    Args:
        value: Either a typed-array dict or a plain list of numbers.

    Returns:
        The decoded array.
    """
    if isinstance(value, list):
        return np.asarray(value, dtype=float)
    return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])


def test_large_numpy_figure_round_trips_exactly() -> None:
    """Large array traces decode to the original arrays and to Plotly's own JSON.

    The data is chosen so its base64 encoding contains the substring ``NaN``,
    which must not stop the payload from parsing as strict JSON.
    """
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 100.0, 20_000)
    ys = [rng.normal(size=x.size) for _ in range(3)]
    fig = go.Figure([go.Scattergl(x=x, y=y, name=f"s{i}") for i, y in enumerate(ys)])
    fig.update_layout(title="I/V <b>sweep</b>")
    put("tok-big", fig)
    raw = get_bytes("tok-big")
    assert b"NaN" in raw
    decoded = _strict_loads(raw)
    assert decoded == json.loads(fig.to_json())
    for trace, y in zip(decoded["data"], ys, strict=True):
        np.testing.assert_array_equal(_decode_array(trace["x"]), x)
        np.testing.assert_array_equal(_decode_array(trace["y"]), y)


def test_non_finite_list_values_encode_as_null() -> None:
    """Non-finite floats outside numpy arrays become ``null``, never NaN tokens."""
    fig = go.Figure(go.Scatter(x=[0.0, 1.0, 2.0], y=[1.0, float("nan"), float("inf")]))
    put("tok-nan", fig)
    decoded = _strict_loads(get_bytes("tok-nan"))
    assert decoded["data"][0]["y"] == [1.0, None, None]


def test_multi_sweep_trace_figure_round_trips() -> None:
    """A multi-sweep figure from build_figure survives the store unchanged."""
    n = 200
    t = np.linspace(0.0, 20.0, n)
    sweeps = [
        Sweep(
            time=t.tolist(),
            voltage=(-65.0 + k * np.sin(t)).tolist(),
            dvdt=(k * np.cos(t)).tolist(),
            total_current=np.zeros(n).tolist(),
            stimulus=np.full(n, float(k)).tolist(),
            channel_gating={"m": np.full(n, 0.05).tolist()},
            clamp_mode=CURRENT_CLAMP,
            label=f"{k} µA/cm²",
            color="",
        )
        for k in range(3)
    ]
    fig = build_figure(sweeps, TraceVisibility(), CURRENT_CLAMP)
    put("tok-sweeps", fig)
    decoded = _strict_loads(get_bytes("tok-sweeps"))
    assert decoded == json.loads(fig.to_json())
    # Compact payload: no per-trace time array, and float32 values.
    for trace, sweep in zip(decoded["data"][::3], sweeps, strict=True):
        assert "x" not in trace
        assert trace["x0"] == 0.0
        assert trace["dx"] == pytest.approx(20.0 / (n - 1))
        assert trace["y"]["dtype"] == "f4"
        np.testing.assert_allclose(_decode_array(trace["y"]), sweep.voltage, rtol=1e-6)


def _raw_array_figure() -> dict:
    """Return a figure dict whose trace values are raw numpy arrays.

    Covers float32 and float64 values, NaN inside an array, a single-sample
    array, and an empty array.

    Returns:
        A new figure dict with a ``uid`` on its first trace.
    """
    y32 = np.linspace(-70.0, 30.0, 50, dtype=np.float32)
    y32[7] = np.nan
    return {
        "data": [
            {
                "type": "scattergl",
                "x": np.linspace(0.0, 5.0, 50),
                "y": y32,
                "name": "float32 with NaN",
                "uid": "abc",
            },
            {"type": "scattergl", "x": np.array([2.5]), "y": np.array([1.0])},
            {
                "type": "scattergl",
                "x": np.array([], dtype=np.float64),
                "y": np.array([], dtype=np.float32),
            },
        ],
        "layout": {"title": {"text": "I/V <b>sweep</b>"}},
    }


def test_raw_numpy_figure_dict_encodes_as_plotly_does() -> None:
    """A figure dict holding numpy arrays encodes to Plotly's own payload.

    Plotly's ``to_dict`` converts arrays to typed-array specs; the encoder
    accepts the arrays directly and must produce the same document.
    """
    plotly_dict = go.Figure(_raw_array_figure()).to_dict()
    expected = _strict_loads(traces._encode_dict(plotly_dict))
    decoded = _strict_loads(traces._encode_dict(_raw_array_figure()))
    # go.Figure adds its default template to the layout; the traces are what
    # the encoder converts.
    assert decoded["data"] == expected["data"]
    assert decoded["layout"] == _raw_array_figure()["layout"]
    first, single, empty = decoded["data"]
    assert first["y"]["dtype"] == "f4"
    assert first["x"]["dtype"] == "f8"
    assert np.isnan(_decode_array(first["y"])[7])
    assert _decode_array(single["x"]).tolist() == [2.5]
    assert (empty["x"], empty["y"]) == ([], [])


def test_encode_dict_leaves_its_input_unchanged() -> None:
    """Encoding a figure dict neither drops its uids nor converts its arrays."""
    fig_dict = _raw_array_figure()
    traces._encode_dict(fig_dict)
    first = fig_dict["data"][0]
    assert first["uid"] == "abc"
    assert isinstance(first["y"], np.ndarray)
    assert first["y"].dtype == np.float32


def test_trace_uids_are_dropped() -> None:
    """Trace ``uid`` values are left out of the stored figure, as in to_json."""
    fig = go.Figure(go.Scatter(x=[0.0, 1.0], y=[1.0, 2.0], uid="abc"))
    put("tok-uid", fig)
    decoded = _strict_loads(get_bytes("tok-uid"))
    assert "uid" not in decoded["data"][0]
    assert decoded == json.loads(fig.to_json())


# ---------------------------------------------------------------------------
# put_traces — trace-only payloads
# ---------------------------------------------------------------------------


def _stored_sweep(n: int = 1001) -> Sweep:
    """Return a Current Clamp sweep to store as a reference trace.

    Args:
        n: Number of time samples.

    Returns:
        The sweep, with a NaN-free voltage ramp and a step stimulus.
    """
    time = np.linspace(0.0, 100.0, n)
    return Sweep(
        time=time.tolist(),
        voltage=np.linspace(-70.0, 30.0, n).tolist(),
        dvdt=np.zeros(n).tolist(),
        total_current=np.zeros(n).tolist(),
        stimulus=np.where(time > 10.0, 5.0, 0.0).tolist(),
        clamp_mode=CURRENT_CLAMP,
        label="Stored 1",
        color="#ff0000",
    )


def test_put_traces_serves_only_the_traces() -> None:
    """A trace-only payload is served as {"data": [...]} with no layout."""
    sweep = _stored_sweep()
    put_traces("tok-traces", build_stored_traces([sweep]))
    resp = TestClient(starlette_app).get("/api/figure/tok-traces")
    assert resp.status_code == 200
    body = _strict_loads(resp.content)
    assert list(body) == ["data"]
    response, stimulus = body["data"]
    assert "uid" not in response
    assert (response["xaxis"], response["yaxis"]) == ("x", "y")
    assert (stimulus["xaxis"], stimulus["yaxis"]) == ("x3", "y3")
    assert response["x0"] == pytest.approx(0.0)
    assert response["dx"] == pytest.approx(0.1)
    np.testing.assert_allclose(
        _decode_array(response["y"]), np.float32(sweep.voltage), rtol=1e-6
    )
    np.testing.assert_allclose(
        _decode_array(stimulus["y"]), np.float32(sweep.stimulus), rtol=1e-6
    )


def test_put_traces_shares_fifo_eviction_with_figures() -> None:
    """Trace-only payloads and figures count against the same bound."""
    put_traces("first", build_stored_traces([_stored_sweep(n=10)]))
    for i in range(traces._MAX_TOKENS):
        put(f"fig{i}", _make_fig())
    assert "first" not in traces._STORE
    assert len(traces._STORE) == traces._MAX_TOKENS
