"""Tests for the bounded store behind the side-channel APIs."""

import pytest

pytest.importorskip("reflex")

from neuroclamp_ui.api._store import SessionStore  # noqa: E402


def _store(max_total_bytes: int = 1000) -> SessionStore[str]:
    """Return an empty store that keeps two entries per session.

    Args:
        max_total_bytes: Limit on the summed size of all entries.

    Returns:
        The store.
    """
    return SessionStore(max_per_session=2, max_total_bytes=max_total_bytes)


def test_session_keeps_its_newest_entries() -> None:
    """A session over its limit loses its oldest entries."""
    store = _store()
    for token in ("a", "b", "c"):
        store.put(token, token.upper(), session="s", size=1)
    assert dict(store) == {"b": "B", "c": "C"}


def test_busy_session_does_not_evict_another() -> None:
    """However much one session stores, another session's entry stays."""
    store = _store()
    store.put("mine", "x", session="quiet", size=1)
    for i in range(100):
        store.put(f"t{i}", "y", session="busy", size=1)
    assert set(store) == {"mine", "t98", "t99"}


def test_total_size_evicts_the_oldest_of_any_session() -> None:
    """Over the total limit, the oldest entries go until the rest fit."""
    store = _store(max_total_bytes=100)
    for i in range(4):
        store.put(f"t{i}", "x", session=f"s{i}", size=30)
    assert set(store) == {"t1", "t2", "t3"}


def test_entry_larger_than_the_total_limit_is_kept() -> None:
    """The newest entry stays even when it alone is over the limit."""
    store = _store(max_total_bytes=100)
    store.put("small", "x", session="a", size=10)
    store.put("huge", "y", session="b", size=500)
    assert dict(store) == {"huge": "y"}


def test_storing_a_token_again_replaces_it() -> None:
    """A repeated token holds the new value and counts once."""
    store = _store(max_total_bytes=100)
    store.put("a", "old", session="s", size=60)
    store.put("a", "new", session="s", size=60)
    assert dict(store) == {"a": "new"}


def test_unknown_token_raises() -> None:
    """Reading a token that is not stored raises KeyError."""
    with pytest.raises(KeyError):
        _store()["nope"]
