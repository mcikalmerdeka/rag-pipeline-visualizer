"""Model registry, embedding backends, and effort mapping."""

from __future__ import annotations

import numpy as np
import pytest

import ragviz.models as models
from ragviz.models import (
    EFFORT_LEVELS,
    EMBEDDING_MODELS,
    MODEL_ID,
    MODEL_LABEL,
    MissingAPIKeyError,
    build_embedding_backend,
    build_language_model,
    resolve_embedding_key,
)


def test_registry_has_two_embeddings_and_one_llm():
    assert set(EMBEDDING_MODELS) == {
        "local:all-MiniLM-L6-v2",
        "openai:text-embedding-3-large",
    }
    assert MODEL_LABEL == "GPT-6 Luna"
    assert MODEL_ID == "gpt-6-luna"
    assert EFFORT_LEVELS == ("None", "Low", "Medium", "High")


@pytest.mark.parametrize(
    ("effort", "expected"),
    [("None", "none"), ("Low", "low"), ("Medium", "medium"), ("High", "high")],
)
def test_language_model_maps_effort_without_temperature(
    monkeypatch, effort, expected
):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(models, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(models, "get_api_key", lambda name: "test-key")

    build_language_model(effort)

    assert captured["model"] == "gpt-6-luna"
    assert captured["reasoning_effort"] == expected
    assert captured["max_tokens"] == 8192
    assert "temperature" not in captured


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(models, "get_api_key", lambda name: None)

    with pytest.raises(MissingAPIKeyError):
        build_language_model("Low")


def test_unknown_effort_raises(monkeypatch):
    monkeypatch.setattr(models, "get_api_key", lambda name: "test-key")

    with pytest.raises(ValueError):
        build_language_model("Extreme")


def test_embedding_override_resolves(monkeypatch):
    monkeypatch.setenv("RAGVIZ_EMBEDDING", "openai:text-embedding-3-large")

    assert resolve_embedding_key() == "openai:text-embedding-3-large"


def test_invalid_embedding_override_falls_back(monkeypatch):
    monkeypatch.setenv("RAGVIZ_EMBEDDING", "not-a-model")

    assert resolve_embedding_key() == "local:all-MiniLM-L6-v2"


def test_local_backend_encodes(monkeypatch):
    class FakeModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            assert normalize_embeddings is True
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(models, "load_sentence_transformer", lambda model_id: FakeModel())

    backend = build_embedding_backend("local:all-MiniLM-L6-v2")
    result = backend.embed(["alpha", "beta"])

    assert result.shape == (2, 4)


def test_openai_backend_encodes(monkeypatch):
    captured = {}

    class FakeOpenAIEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def embed_documents(self, texts):
            return [[1.0, 2.0] for _ in texts]

    monkeypatch.setattr(models, "OpenAIEmbeddings", FakeOpenAIEmbeddings)
    monkeypatch.setattr(models, "get_api_key", lambda name: "test-key")

    backend = build_embedding_backend("openai:text-embedding-3-large")
    result = backend.embed(["alpha"])

    assert captured["model"] == "text-embedding-3-large"
    assert result.shape == (1, 2)
