"""Smoke tests that boot the Streamlit app without network calls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import ragviz.runtime as runtime
import ragviz.session as session
from ragviz.chat import ChatMessage
from ragviz.documents import Chunk
from ragviz.pipeline import IndexState, RetrievalResult, build_prompt
from ragviz.prompts import DEFAULT_SYSTEM_PROMPT
from ragviz.retrieval import BM25Index
from ragviz.store import RetrievalHit

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def _test_api_key(monkeypatch):
    """Keep smoke tests hermetic even when .env has no key."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def make_index_state() -> IndexState:
    chunks = [
        Chunk(
            text="alpha content",
            metadata={
                "filename": "a.txt",
                "file_type": "TEXT",
                "chunk_index": 0,
                "total_chunks": 1,
            },
        )
    ]
    return IndexState(
        chunks=chunks,
        embeddings=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        bm25=BM25Index(chunks),
        signature=session.index_signature(
            "test-source", "local:all-MiniLM-L6-v2", 1000, 200
        ),
        embedding_key="local:all-MiniLM-L6-v2",
        chunk_size=1000,
        chunk_overlap=200,
        source_name="a.txt",
    )


def make_retrieval() -> RetrievalResult:
    hit = RetrievalHit(
        chunk_index=0,
        text="alpha content",
        metadata={
            "filename": "a.txt",
            "file_type": "TEXT",
            "chunk_index": 0,
            "total_chunks": 1,
        },
        similarity=0.9,
        dense_rank=1,
        fused_score=0.9,
    )
    return RetrievalResult(
        query="alpha",
        k=1,
        mode="Dense",
        reranked=False,
        hits=[hit],
        query_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        notes=[],
    )


def test_app_boots_without_exception():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()

    assert not app.exception
    assert app.title[0].value == "RAG Pipeline Visualizer"
    assert app.get("file_uploader")


def test_app_renders_seeded_index_and_retrieval():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["index_state"] = make_index_state()
    app.session_state["retrieval"] = make_retrieval()

    app.run()

    assert not app.exception
    assert app.get("dataframe")


def test_augment_stage_renders_with_retrieval():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["retrieval"] = make_retrieval()
    app.session_state["stage"] = "2 · Augment"

    app.run()

    assert not app.exception
    assert app.get("text_area")
    assert app.session_state["prompt"] is not None


def test_generate_stage_renders_with_prompt():
    prompt = build_prompt(
        "alpha",
        make_retrieval().hits,
        DEFAULT_SYSTEM_PROMPT,
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["prompt"] = prompt
    app.session_state["stage"] = "3 · Generate"

    app.run()

    assert not app.exception
    assert any(button.label == "Generate answer" for button in app.button)


def test_chat_stage_renders_with_index():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["index_state"] = make_index_state()
    app.session_state["source_fingerprint"] = "test-source"
    app.session_state["stage"] = "4 · Chat"

    app.run()

    assert not app.exception
    assert app.chat_input


def test_chat_stage_renders_seeded_messages():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["index_state"] = make_index_state()
    app.session_state["source_fingerprint"] = "test-source"
    app.session_state["messages"] = [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="assistant", content="hi"),
    ]
    app.session_state["stage"] = "4 · Chat"

    app.run()

    assert not app.exception
    assert app.chat_input


def test_augment_continue_switches_to_generate():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["retrieval"] = make_retrieval()
    app.session_state["stage"] = "2 · Augment"

    app.run()
    assert not app.exception

    button = next(
        button for button in app.button if button.label == "Continue to generation"
    )
    button.click().run()

    assert not app.exception
    assert any(button.label == "Generate answer" for button in app.button)


def test_generate_empty_state_go_to_augment():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["stage"] = "3 · Generate"

    app.run()
    assert not app.exception

    button = next(button for button in app.button if button.label == "Go to Augment")
    button.click().run()

    assert not app.exception
    assert any(
        button.label == "Go to Index & retrieve" for button in app.button
    )


def test_chat_empty_state_go_to_index():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["stage"] = "4 · Chat"

    app.run()
    assert not app.exception

    button = next(
        button for button in app.button if button.label == "Go to Index & retrieve"
    )
    button.click().run()

    assert not app.exception
    assert app.get("file_uploader")


def test_build_index_and_search_from_text(monkeypatch):
    class FakeEmbedding:
        def embed(self, texts):
            return np.array(
                [[float(len(text) % 7), 1.0, 0.0] for text in texts],
                dtype=np.float32,
            )

    monkeypatch.setattr(
        runtime,
        "get_embedding_backend",
        lambda key: FakeEmbedding(),
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["source_text"] = "alpha beta gamma " * 60
    app.session_state["rerank_enabled"] = False

    app.run()
    build = next(button for button in app.button if button.label == "Build index")
    build.click().run()

    assert not app.exception
    assert app.session_state["index_state"] is not None

    query = next(field for field in app.text_input if field.label == "Query")
    query.set_value("alpha")
    search = next(
        button for button in app.button if button.label == "Search chunks"
    )
    search.click().run()

    assert not app.exception
    assert app.get("dataframe")


def test_stale_index_shows_rebuild_warning():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["index_state"] = make_index_state()
    app.session_state["source_fingerprint"] = "different-source"
    app.session_state["stage"] = "1 · Index & retrieve"

    app.run()

    assert not app.exception
    assert any("Rebuild the index" in warning.value for warning in app.warning)


def test_chat_missing_key_shows_setup_card_and_history(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["index_state"] = make_index_state()
    app.session_state["source_fingerprint"] = "test-source"
    app.session_state["messages"] = [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="assistant", content="hi"),
    ]
    app.session_state["stage"] = "4 · Chat"

    app.run()

    assert not app.exception
    assert any(
        "OPENAI_API_KEY is not configured" in error.value for error in app.error
    )
    assert any("hello" in markdown.value for markdown in app.markdown)
    assert not app.chat_input


def test_chat_history_shows_standalone_query():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["index_state"] = make_index_state()
    app.session_state["source_fingerprint"] = "test-source"
    app.session_state["messages"] = [
        ChatMessage(
            role="assistant",
            content="answer",
            standalone_question="rewritten question",
            retrieval_mode="Hybrid",
            reranked=True,
        )
    ]
    app.session_state["stage"] = "4 · Chat"

    app.run()

    assert not app.exception
    assert any(
        "Searched for: rewritten question" in caption.value
        for caption in app.caption
    )
