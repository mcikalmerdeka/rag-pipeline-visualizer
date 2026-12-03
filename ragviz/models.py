"""Model registry, embedding backends, and effort-aware LLM construction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import get_api_key, get_secret

logger = logging.getLogger(__name__)

MODEL_LABEL = "GPT-6 Luna"
MODEL_ID = "gpt-6-luna"
EFFORT_LEVELS = ("None", "Low", "Medium", "High")
DEFAULT_EFFORT = "Low"
LLM_MAX_TOKENS = 8192
DEFAULT_EMBEDDING_KEY = "local:all-MiniLM-L6-v2"


class MissingAPIKeyError(Exception):
    """Raised when the selected provider's API key is not configured."""


@dataclass(frozen=True)
class EmbeddingSpec:
    """Everything the app needs to know about one embedding model."""

    key: str
    label: str
    provider: Literal["local", "openai"]
    model_id: str


EMBEDDING_MODELS: dict[str, EmbeddingSpec] = {
    DEFAULT_EMBEDDING_KEY: EmbeddingSpec(
        key=DEFAULT_EMBEDDING_KEY,
        label="MiniLM-L6 (local, fast)",
        provider="local",
        model_id="all-MiniLM-L6-v2",
    ),
    "openai:text-embedding-3-large": EmbeddingSpec(
        key="openai:text-embedding-3-large",
        label="OpenAI 3-large (cloud)",
        provider="openai",
        model_id="text-embedding-3-large",
    ),
}


class EmbeddingBackend(Protocol):
    """Uniform interface for local and cloud embeddings."""

    def embed(self, texts: list[str]) -> np.ndarray: ...


def load_sentence_transformer(model_id: str):
    """Import and load the local sentence-transformer lazily."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


class LocalEmbeddingBackend:
    """Sentence-Transformers embeddings with normalized vectors."""

    def __init__(self, model_id: str):
        self._model = load_sentence_transformer(model_id)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


class OpenAIEmbeddingBackend:
    """OpenAI embeddings through LangChain."""

    def __init__(self, model_id: str, api_key: str):
        self._client = OpenAIEmbeddings(model=model_id, api_key=api_key)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._client.embed_documents(texts), dtype=np.float32)


def resolve_embedding_key() -> str:
    """Resolve the configured embedding model, falling back to the local one."""
    configured = get_secret("RAGVIZ_EMBEDDING")
    if configured:
        if configured in EMBEDDING_MODELS:
            return configured
        logger.warning(
            "Unknown RAGVIZ_EMBEDDING value %r; using %s",
            configured,
            DEFAULT_EMBEDDING_KEY,
        )
    return DEFAULT_EMBEDDING_KEY


def build_embedding_backend(key: str) -> EmbeddingBackend:
    """Build the embedding backend for a registry key."""
    spec = EMBEDDING_MODELS.get(key)
    if spec is None:
        raise ValueError(f"Unknown embedding model: {key}")

    if spec.provider == "local":
        return LocalEmbeddingBackend(spec.model_id)

    api_key = get_api_key("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not configured. Add it to your .env file or "
            "Streamlit secrets, or switch to the local embedding model."
        )
    return OpenAIEmbeddingBackend(spec.model_id, api_key)


def build_language_model(effort_label: str) -> BaseChatModel:
    """Build GPT-6 Luna with the chosen reasoning effort."""
    if effort_label not in EFFORT_LEVELS:
        raise ValueError(
            f"Unsupported effort '{effort_label}'. Choose one of: "
            f"{', '.join(EFFORT_LEVELS)}."
        )

    api_key = get_api_key("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not configured. Add it to your .env file or "
            "Streamlit secrets."
        )

    return ChatOpenAI(
        model=MODEL_ID,
        api_key=api_key,
        max_tokens=LLM_MAX_TOKENS,
        reasoning_effort=effort_label.lower(),
    )
