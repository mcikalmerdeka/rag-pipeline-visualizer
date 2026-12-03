"""Streamlit-cached resource accessors."""

from __future__ import annotations

import streamlit as st

from .models import (
    EmbeddingBackend,
    build_embedding_backend,
    build_language_model,
)
from .retrieval import FlashRankReranker


@st.cache_resource
def get_embedding_backend(key: str) -> EmbeddingBackend:
    """Load and cache the selected embedding backend."""
    return build_embedding_backend(key)


@st.cache_resource
def get_language_model(effort_label: str):
    """Build and cache GPT-6 Luna for one effort level."""
    return build_language_model(effort_label)


@st.cache_resource
def get_reranker() -> FlashRankReranker:
    """Load and cache the FlashRank cross-encoder."""
    return FlashRankReranker()
