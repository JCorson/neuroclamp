"""Tests for the side-channel figure store (neuroclamp_ui/api/traces.py)."""

import asyncio
import base64
import json
import time

import numpy as np
import pytest

pytest.importorskip("plotly")
pytest.importorskip("starlette")

import httpx2  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from neuroclamp.constants import CURRENT_CLAMP, VOLTAGE_CLAMP  # noqa: E402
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
    compute_trace_visibility_map,
)
from neuroclamp_ui.sweep import Sweep  # noqa: E402


def _make_fig(n_traces: int = 2, n_pts: int = 10) -> dict:
    """Return a small figure dict with *n_traces* scattergl traces.

    Args:
        n_traces: Number of scattergl traces to add.
        n_pts: Number of data points per trace.

    Returns:
        A figure dict with numpy trace values, as ``build_figure`` returns.
    """
    x = np.linspace(0.0, 1.0, n_pts)
    return {
        "data": [
            {"type": "scattergl", "x": x, "y": np.sin(x + i), "name": f"trace-{i}"}
            for i in range(n_traces)
        ],
        "layout": {},
    }


@pytest.fixture(autouse=True)
def _clear_store():
    """Reset the side-channel figure store to empty before each test."""
    traces._STORE.clear()


# ---------------------------------------------------------------------------
# put / get_bytes and eviction
# ---------------------------------------------------------------------------


def test_put_and_get_round_trip() -> None:
    """Put then get_bytes returns valid JSON-encoded figure dict."""
    fig = _make_fig()
    put("tok1", fig, session="s")
    raw = get_bytes("tok1")
    decoded = json.loads(raw)
    assert "data" in decoded
    assert len(decoded["data"]) == 2


def test_trace_values_preserved() -> None:
    """Float values in the stored figure match the original arrays exactly."""
    fig = _make_fig(n_traces=1, n_pts=5)
    put("tok-vals", fig, session="s")
    decoded = json.loads(get_bytes("tok-vals"))
    trace = decoded["data"][0]
    np.testing.assert_array_equal(_decode_array(trace["x"]), fig["data"][0]["x"])
    np.testing.assert_array_equal(_decode_array(trace["y"]), fig["data"][0]["y"])


def test_missing_token_raises() -> None:
    """get_bytes raises KeyError for an unknown token."""
    with pytest.raises(KeyError):
        get_bytes("no-such-token")


def test_session_keeps_its_newest_figures() -> None:
    """A session's oldest figure goes when it holds more than _MAX_PER_SESSION."""
    max_t = traces._MAX_PER_SESSION
    fig = _make_fig()
    tokens = [f"t{i}" for i in range(max_t + 1)]
    for tok in tokens:
        put(tok, fig, session="s")
    assert len(traces._STORE) == max_t
    assert tokens[0] not in traces._STORE
    for tok in tokens[1:]:
        assert tok in traces._STORE


# ---------------------------------------------------------------------------
# Starlette HTTP route
# ---------------------------------------------------------------------------


def test_route_200_for_known_token() -> None:
    """GET /api/figure/{token} returns 200 with JSON body for a known token."""
    put("tok-http", _make_fig(), session="s")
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
    put("tok-big", fig.to_dict(), session="s")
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
    put("tok-nan", fig.to_dict(), session="s")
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
    put("tok-sweeps", fig, session="s")
    decoded = _strict_loads(get_bytes("tok-sweeps"))
    assert decoded == json.loads(go.Figure(fig).to_json())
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
    put("tok-uid", fig.to_dict(), session="s")
    decoded = _strict_loads(get_bytes("tok-uid"))
    assert "uid" not in decoded["data"][0]
    assert decoded == json.loads(fig.to_json())


# ---------------------------------------------------------------------------
# build_figure's dict payload matches Plotly's serialization of the same figure
# ---------------------------------------------------------------------------


def _sweep(
    mode: str = CURRENT_CLAMP,
    n: int = 101,
    label: str = "",
    color: str = "",
    time: np.ndarray | None = None,
    voltage: np.ndarray | None = None,
) -> Sweep:
    """Return a sweep with known and unknown channels and gates.

    ``Ifoo`` and ``zz`` have no entry in the channel and gating color maps,
    so their traces have no line color.

    Args:
        mode: Clamp mode of the sweep.
        n: Number of samples.
        label: Sweep label.
        color: Sweep color.
        time: Time samples; evenly spaced over 0-10 ms when ``None``.
        voltage: Current Clamp voltage; a sine when ``None``.

    Returns:
        The sweep.
    """
    t = np.linspace(0.0, 10.0, n) if time is None else time
    is_cc = mode == CURRENT_CLAMP
    v = -65.0 + 10.0 * np.sin(t) if voltage is None else voltage
    return Sweep(
        time=t,
        voltage=v if is_cc else np.array([]),
        dvdt=np.zeros(n) if is_cc else np.array([]),
        total_current=np.cos(t),
        stimulus=np.where(t > 2.0, 5.0, 0.0),
        channel_currents={} if is_cc else {"INa": -np.sin(t), "Ifoo": 0.5 * t},
        channel_gating={"m": np.full(n, 0.05), "h": np.full(n, 0.6), "zz": 0.01 * t},
        clamp_mode=mode,
        label=label,
        color=color,
    )


def _figure_cases() -> dict[str, tuple[list[Sweep], dict]]:
    """Return build_figure argument sets covering every trace variant.

    Returns:
        Mapping of case id to ``(sweeps, build_figure keyword arguments)``.
    """
    cc = [_sweep(label=f"{k} µA/cm²", color="#123456") for k in range(3)]
    vc = [_sweep(VOLTAGE_CLAMP, label=f"{k} mV") for k in range(2)]
    uneven = np.linspace(0.0, 10.0, 101)
    uneven[5] += 0.03
    with_nan = -65.0 + np.sin(np.linspace(0.0, 10.0, 101))
    with_nan[7] = np.nan
    hidden = TraceVisibility(
        voltage=False, channel_currents={"INa": False}, channel_gating={"h": False}
    )
    return {
        "cc_single": (cc[:1], {}),
        "cc_multi_with_stored_vc": (cc, {"stored_traces": vc[:1]}),
        "vc_single_with_stored_cc": (vc[:1], {"stored_traces": [cc[0], _sweep()]}),
        "vc_multi": (vc, {"clamp_mode": VOLTAGE_CLAMP}),
        "no_hover_multi": (cc, {"show_hover": False}),
        "hidden_rows_cc": (cc[:1], {"visibility": hidden}),
        "hidden_rows_vc": (vc, {"visibility": hidden, "clamp_mode": VOLTAGE_CLAMP}),
        "uneven_time": ([_sweep(time=uneven)], {}),
        "nan_voltage": ([_sweep(voltage=with_nan)], {}),
        "single_sample": ([_sweep(n=1)], {}),
        "empty_sweep": ([_sweep(n=0)], {}),
        "no_sweeps": ([], {"stored_traces": [_sweep()]}),
    }


@pytest.mark.parametrize("case", list(_figure_cases()))
def test_figure_dict_payload_matches_plotly_serialization(case: str) -> None:
    """build_figure's dict encodes to the payload of the same figure in Plotly.

    The reference loads the dict into ``go.Figure``, which validates every
    property, and serializes it with Plotly's ``to_dict``.

    Args:
        case: Id of the build_figure argument set.
    """
    sweeps, kwargs = _figure_cases()[case]
    kwargs = {"visibility": TraceVisibility(), "clamp_mode": CURRENT_CLAMP, **kwargs}
    payload = traces._encode_dict(build_figure(sweeps, **kwargs))
    reference = traces._encode_dict(go.Figure(build_figure(sweeps, **kwargs)).to_dict())
    assert _strict_loads(payload) == _strict_loads(reference)


def test_figure_dict_trace_order_matches_visibility_map() -> None:
    """The visibility map's indices point at the traces they control."""
    sweeps = [_sweep(VOLTAGE_CLAMP, label=f"{k} mV") for k in range(2)]
    stored = [_sweep()]
    fig = build_figure(sweeps, TraceVisibility(), VOLTAGE_CLAMP, stored_traces=stored)
    vis_map = compute_trace_visibility_map(
        sweeps,
        VOLTAGE_CLAMP,
        additional_current_field_map={"INa": "show_na_current"},
        additional_gating_field_map={"h": "show_na_gating"},
        stored_traces=stored,
    )
    names = [trace["name"] for trace in fig["data"]]
    assert [names[i] for i in vis_map["show_total_current"]] == [
        "I_total",
        "1 mV I_total",
    ]
    assert [names[i] for i in vis_map["show_na_current"]] == ["I_Na", "1 mV I_Na"]
    assert [names[i] for i in vis_map["show_na_gating"]] == ["h", "h"]
    # Per sweep: total current, two channel currents, three gates, command;
    # then the stored sweep's response and stimulus.
    sweep_of_trace = [trace["meta"]["sweep"] for trace in fig["data"]]
    assert sweep_of_trace == [0] * 7 + [1] * 7 + [-1, -1]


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
    put_traces("tok-traces", build_stored_traces([sweep]), session="s")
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


def test_put_traces_shares_the_session_bound_with_figures() -> None:
    """Trace-only payloads and figures count against the same bound."""
    put_traces("first", build_stored_traces([_stored_sweep(n=10)]), session="s")
    for i in range(traces._MAX_PER_SESSION):
        put(f"fig{i}", _make_fig(), session="s")
    assert "first" not in traces._STORE
    assert len(traces._STORE) == traces._MAX_PER_SESSION


# ---------------------------------------------------------------------------
# wait_fetched
# ---------------------------------------------------------------------------


async def test_wait_fetched_returns_once_the_figure_is_requested() -> None:
    """The wait ends when a browser requests the figure, not before."""
    put("tok-wait", _make_fig(), session="s")
    waiting = asyncio.create_task(traces.wait_fetched("tok-wait", 30.0))
    _, pending = await asyncio.wait({waiting}, timeout=0.05)
    assert pending
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(starlette_app), base_url="http://test"
    ) as client:
        assert (await client.get("/api/figure/tok-wait")).status_code == 200
    assert await asyncio.wait_for(waiting, 10.0) is True


@pytest.mark.parametrize("stored", [True, False], ids=["unfetched", "evicted"])
async def test_wait_fetched_takes_the_timeout_when_no_request_comes(
    stored: bool,
) -> None:
    """Without a request the wait lasts the timeout, even for an evicted token.

    Args:
        stored: Whether the token is still in the store.
    """
    if stored:
        put("tok-lost", _make_fig(), session="s")
    start = time.monotonic()
    assert await traces.wait_fetched("tok-lost", 0.05) is False
    assert time.monotonic() - start >= 0.04
