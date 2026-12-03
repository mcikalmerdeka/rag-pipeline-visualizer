"""Session-state defaults, signatures, and reset behavior."""

from __future__ import annotations

from types import SimpleNamespace

import ragviz.session as session


class FakeStore:
    def __init__(self):
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


def test_stages_are_four():
    assert session.STAGES == (
        "1 · Index & retrieve",
        "2 · Augment",
        "3 · Generate",
        "4 · Chat",
    )


def test_signature_changes_with_every_input():
    base = session.index_signature("source", "local:all-MiniLM-L6-v2", 1000, 200)

    assert base == session.index_signature(
        "source", "local:all-MiniLM-L6-v2", 1000, 200
    )
    assert base != session.index_signature(
        "other", "local:all-MiniLM-L6-v2", 1000, 200
    )
    assert base != session.index_signature(
        "source", "openai:text-embedding-3-large", 1000, 200
    )
    assert base != session.index_signature(
        "source", "local:all-MiniLM-L6-v2", 500, 200
    )
    assert base != session.index_signature(
        "source", "local:all-MiniLM-L6-v2", 1000, 50
    )


def test_init_session_state_sets_defaults(monkeypatch):
    state = {}
    monkeypatch.setattr(session, "st", SimpleNamespace(session_state=state))
    monkeypatch.setattr(session, "resolve_embedding_key", lambda: "local:all-MiniLM-L6-v2")

    session.init_session_state()

    assert state["stage"] == session.STAGES[0]
    assert state["embedding_choice"] == "local:all-MiniLM-L6-v2"
    assert state["chunk_size"] == 1000
    assert state["chunk_overlap"] == 200
    assert state["retrieval_mode"] == "Hybrid"
    assert state["rerank_enabled"] is True
    assert state["effort"] == "Low"
    assert state["messages"] == []
    assert state["index_state"] is None
    assert state["source_text"] == ""


def test_init_session_state_normalizes_invalid_retrieval_mode(monkeypatch):
    state = {"retrieval_mode": None}
    monkeypatch.setattr(session, "st", SimpleNamespace(session_state=state))
    monkeypatch.setattr(session, "resolve_embedding_key", lambda: "local:all-MiniLM-L6-v2")

    session.init_session_state()

    assert state["retrieval_mode"] == "Hybrid"


def test_reset_index_clears_downstream_state(monkeypatch):
    store = FakeStore()
    state = {
        "index_state": object(),
        "retrieval": object(),
        "prompt": object(),
        "generation": object(),
        "messages": [{"role": "user", "content": "hi"}],
        "visual_cache": {"key": "value"},
        "store": store,
    }
    monkeypatch.setattr(session, "st", SimpleNamespace(session_state=state))

    session.reset_index()

    assert state["index_state"] is None
    assert state["retrieval"] is None
    assert state["prompt"] is None
    assert state["generation"] is None
    assert state["messages"] == []
    assert state["visual_cache"] == {}
    assert store.reset_calls == 1


def test_reset_chat_clears_messages_only(monkeypatch):
    index_state = object()
    state = {"messages": [{"role": "user", "content": "hi"}], "index_state": index_state}
    monkeypatch.setattr(session, "st", SimpleNamespace(session_state=state))

    session.reset_chat()

    assert state["messages"] == []
    assert state["index_state"] is index_state


def test_clear_session_empties_session_state(monkeypatch):
    state = {"stage": session.STAGES[0], "messages": [], "index_state": object()}
    monkeypatch.setattr(session, "st", SimpleNamespace(session_state=state))

    session.clear_session()

    assert state == {}
