"""Session-state keys, defaults, signatures, and reset helpers."""

from __future__ import annotations

import streamlit as st

from .config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_REDUCTION_METHOD,
    DEFAULT_RERANK,
    DEFAULT_RETRIEVAL_K,
    DEFAULT_RETRIEVAL_MODE,
)
from .models import DEFAULT_EFFORT, resolve_embedding_key
from .pipeline import build_signature
from .prompts import DEFAULT_SYSTEM_PROMPT

STAGES = (
    "1 · Index & retrieve",
    "2 · Augment",
    "3 · Generate",
    "4 · Chat",
)

STAGE = "stage"
EMBEDDING_CHOICE = "embedding_choice"
CHUNK_SIZE = "chunk_size"
CHUNK_OVERLAP = "chunk_overlap"
REDUCTION_METHOD = "reduction_method"
RETRIEVAL_MODE = "retrieval_mode"
RERANK_ENABLED = "rerank_enabled"
EFFORT = "effort"
SYSTEM_PROMPT = "system_prompt"
SOURCE_TEXT = "source_text"
SOURCE_NAME = "source_name"
SOURCE_MANUAL_NAME = "source_manual_name"
SOURCE_FINGERPRINT = "source_fingerprint"
FILE_CACHE = "file_cache"
INDEX_STATE = "index_state"
RETRIEVAL = "retrieval"
PROMPT = "prompt"
GENERATION = "generation"
MESSAGES = "messages"
VISUAL_CACHE = "visual_cache"
STORE = "store"
TOP_K = "top_k"
VIZ_MODE = "viz_mode"
N_NEIGHBORS = "n_neighbors"
SIMILARITY_THRESHOLD = "similarity_threshold"
NETWORK_LAYOUT = "network_layout"
SAMPLE_CHOICE = "sample_choice"


def init_session_state() -> None:
    """Create every key the app expects exactly once."""
    state = st.session_state
    state.setdefault(STAGE, STAGES[0])
    state.setdefault(EMBEDDING_CHOICE, resolve_embedding_key())
    state.setdefault(CHUNK_SIZE, DEFAULT_CHUNK_SIZE)
    state.setdefault(CHUNK_OVERLAP, DEFAULT_CHUNK_OVERLAP)
    state.setdefault(REDUCTION_METHOD, DEFAULT_REDUCTION_METHOD)
    state.setdefault(RETRIEVAL_MODE, DEFAULT_RETRIEVAL_MODE)
    if state[RETRIEVAL_MODE] not in {"Dense", "Hybrid"}:
        state[RETRIEVAL_MODE] = DEFAULT_RETRIEVAL_MODE
    state.setdefault(RERANK_ENABLED, DEFAULT_RERANK)
    state.setdefault(EFFORT, DEFAULT_EFFORT)
    state.setdefault(SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT)
    state.setdefault(SOURCE_TEXT, "")
    state.setdefault(SOURCE_NAME, "manual_input.txt")
    state.setdefault(SOURCE_MANUAL_NAME, "manual_input.txt")
    state.setdefault(SOURCE_FINGERPRINT, "")
    state.setdefault(FILE_CACHE, {})
    state.setdefault(INDEX_STATE, None)
    state.setdefault(RETRIEVAL, None)
    state.setdefault(PROMPT, None)
    state.setdefault(GENERATION, None)
    state.setdefault(MESSAGES, [])
    state.setdefault(VISUAL_CACHE, {})
    state.setdefault(STORE, None)
    state.setdefault(TOP_K, DEFAULT_RETRIEVAL_K)
    state.setdefault(VIZ_MODE, "3D map")
    state.setdefault(N_NEIGHBORS, 5)
    state.setdefault(SIMILARITY_THRESHOLD, 0.3)
    state.setdefault(NETWORK_LAYOUT, "spring")


def index_signature(
    source_fingerprint: str,
    embedding_key: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Hash the source and settings that invalidate an index."""
    return build_signature(
        source_fingerprint,
        embedding_key,
        chunk_size,
        chunk_overlap,
    )


def reset_index() -> None:
    """Clear the index and every result derived from it."""
    state = st.session_state
    state[INDEX_STATE] = None
    state[RETRIEVAL] = None
    state[PROMPT] = None
    state[GENERATION] = None
    state[MESSAGES] = []
    state[VISUAL_CACHE] = {}
    state[SOURCE_FINGERPRINT] = ""

    store = state.get(STORE)
    if store is not None:
        store.reset()


def reset_chat() -> None:
    """Clear the chat transcript without touching the index."""
    st.session_state[MESSAGES] = []


def clear_session() -> None:
    """Clear all session state for a full reset."""
    st.session_state.clear()
