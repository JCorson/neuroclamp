"""Tests for the export store (neuroclamp_ui/api/exports.py)."""

import pytest

pytest.importorskip("starlette")

from starlette.testclient import TestClient  # noqa: E402

from neuroclamp_ui.api import exports  # noqa: E402
from neuroclamp_ui.api.exports import download_js, put, starlette_app  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_store():
    """Reset the export store to empty before each test."""
    exports._STORE.clear()


def test_route_serves_csv_attachment() -> None:
    """GET returns 200 with the payload, CSV media type and attachment header."""
    put("tok", "neuroclamp_x.csv", b"a,b\n1,2\n", session="s")
    resp = TestClient(starlette_app).get("/api/export/tok")
    assert resp.status_code == 200
    assert resp.content == b"a,b\n1,2\n"
    assert resp.headers["content-type"] == "text/csv; charset=utf-8"
    assert (
        resp.headers["content-disposition"] == 'attachment; filename="neuroclamp_x.csv"'
    )


def test_repeated_get_succeeds() -> None:
    """A retried or duplicated request for the same token still succeeds."""
    put("tok", "f.csv", b"x", session="s")
    client = TestClient(starlette_app)
    assert client.get("/api/export/tok").status_code == 200
    assert client.get("/api/export/tok").status_code == 200


@pytest.mark.parametrize("name", ['a"b.csv', "a\r\nX: y.csv", "", "a b.csv", "é.csv"])
def test_put_rejects_unsafe_filename(name: str) -> None:
    """Filenames that could inject header content are refused."""
    with pytest.raises(ValueError):
        put("tok", name, b"x", session="s")
    assert "tok" not in exports._STORE


def test_unknown_token_404() -> None:
    """GET for an unknown token returns 404."""
    assert TestClient(starlette_app).get("/api/export/nope").status_code == 404


def test_session_keeps_its_newest_exports() -> None:
    """A session's oldest export goes when it holds more than _MAX_PER_SESSION."""
    tokens = [f"t{i}" for i in range(exports._MAX_PER_SESSION + 1)]
    for tok in tokens:
        put(tok, "f.csv", b"x", session="s")
    assert len(exports._STORE) == exports._MAX_PER_SESSION
    assert tokens[0] not in exports._STORE
    assert tokens[-1] in exports._STORE
    assert TestClient(starlette_app).get(f"/api/export/{tokens[0]}").status_code == 404


def test_simultaneous_exports_of_many_sessions_all_download() -> None:
    """Exports of other sessions do not evict one that is still to be fetched."""
    sessions = [f"s{i}" for i in range(3 * exports._MAX_PER_SESSION)]
    for session in sessions:
        put(f"tok-{session}", "f.csv", b"x", session=session)
    client = TestClient(starlette_app)
    statuses = [client.get(f"/api/export/tok-{s}").status_code for s in sessions]
    assert statuses == [200] * len(sessions)


def test_download_js_targets_export_route() -> None:
    """The download snippet loads /api/export/{token} in a self-removing iframe."""
    js = download_js("http://example.test", "tok123")
    assert '"http://example.test/api/export/tok123"' in js
    assert "iframe" in js
    assert "remove()" in js
