"""Session-scoped Chroma dense store."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from ragviz.documents import Chunk
from ragviz.store import VectorStore


def make_chunks() -> list[Chunk]:
    return [
        Chunk(
            text="alpha text",
            metadata={
                "filename": "a.txt",
                "file_type": "TEXT",
                "chunk_index": 0,
                "total_chunks": 2,
            },
        ),
        Chunk(
            text="beta text",
            metadata={
                "filename": "b.txt",
                "file_type": "TEXT",
                "chunk_index": 1,
                "total_chunks": 2,
                "page_number": None,
            },
        ),
    ]


def make_store() -> VectorStore:
    return VectorStore(collection_name=f"test_{uuid4().hex}")


def test_add_and_query_returns_hits_with_similarity_and_ranks():
    store = make_store()
    embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    assert store.add(make_chunks(), embeddings) == 2

    hits = store.query(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=2)

    assert len(hits) == 2
    assert hits[0].chunk_index == 0
    assert hits[0].similarity > hits[1].similarity
    assert hits[0].dense_rank == 1
    assert hits[0].metadata["filename"] == "a.txt"


def test_none_metadata_values_are_dropped():
    store = make_store()
    store.add(make_chunks(), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    hits = store.query(np.array([0.0, 1.0], dtype=np.float32), k=1)

    assert hits[0].chunk_index == 1
    assert "page_number" not in hits[0].metadata


def test_reset_clears_the_collection():
    store = make_store()
    store.add(make_chunks(), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    store.reset()

    assert store.count() == 0
    with pytest.raises(ValueError, match="empty"):
        store.query(np.array([1.0, 0.0], dtype=np.float32))


def test_query_caps_k_at_collection_size():
    store = make_store()
    store.add(make_chunks(), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    hits = store.query(np.array([1.0, 0.0], dtype=np.float32), k=10)

    assert len(hits) == 2


def test_empty_store_query_raises():
    store = make_store()

    with pytest.raises(ValueError, match="empty"):
        store.query(np.array([1.0, 0.0], dtype=np.float32))


def test_default_stores_are_isolated():
    store_a = VectorStore()
    store_b = VectorStore()

    store_a.add(make_chunks(), np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    assert store_a.count() == 2
    assert store_b.count() == 0
