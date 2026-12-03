"""BM25, reciprocal rank fusion, and reranking behavior."""

from __future__ import annotations

import numpy as np

from ragviz.documents import Chunk
from ragviz.retrieval import (
    BM25Index,
    RetrievalConfig,
    candidate_count,
    reciprocal_rank_fusion,
    retrieve_candidates,
)
from ragviz.store import RetrievalHit


def make_chunks() -> list[Chunk]:
    return [
        Chunk(
            text="machine learning models learn patterns from data",
            metadata={"filename": "ml.txt", "chunk_index": 0, "total_chunks": 3},
        ),
        Chunk(
            text="climate change affects global weather patterns",
            metadata={"filename": "climate.txt", "chunk_index": 1, "total_chunks": 3},
        ),
        Chunk(
            text="space exploration reaches distant planets",
            metadata={"filename": "space.txt", "chunk_index": 2, "total_chunks": 3},
        ),
    ]


def make_hit(chunks: list[Chunk], index: int, similarity: float) -> RetrievalHit:
    return RetrievalHit(
        chunk_index=index,
        text=chunks[index].text,
        metadata=dict(chunks[index].metadata),
        similarity=similarity,
        dense_rank=index + 1,
        fused_score=similarity,
    )


class FakeStore:
    def __init__(self, hits: list[RetrievalHit]):
        self._hits = hits
        self.requested_k: list[int] = []

    def query(self, query_embedding, k):
        self.requested_k.append(k)
        return self._hits[:k]


class ReversingReranker:
    def rerank(self, query, hits, top_k):
        reversed_hits = list(reversed(hits))
        for position, hit in enumerate(reversed_hits):
            hit.rerank_score = float(position)
        return reversed_hits[:top_k]


class ExplodingReranker:
    def rerank(self, query, hits, top_k):
        raise RuntimeError("model download failed")


def test_bm25_ranks_exact_term_first():
    index = BM25Index(make_chunks())

    results = index.search("machine learning", k=3)

    assert results[0][0] == 0
    assert results[0][1] > 0


def test_bm25_empty_corpus_is_safe():
    index = BM25Index([])

    assert index.search("anything", k=3) == []


def test_rrf_favors_document_in_both_rankings():
    scores = reciprocal_rank_fusion([[0, 1, 2], [3, 1, 4]])

    assert scores[1] > scores[0]
    assert scores[1] > scores[3]


def test_candidate_count_caps_at_index_size():
    assert candidate_count(3, 3) == 3
    assert candidate_count(3, 100) == 20
    assert candidate_count(10, 100) == 40


def test_hybrid_returns_dense_and_lexical_ranks():
    chunks = make_chunks()
    store = FakeStore([make_hit(chunks, 0, 0.9), make_hit(chunks, 1, 0.7)])
    bm25 = BM25Index(chunks)

    hits, notes = retrieve_candidates(
        "space exploration",
        np.zeros(3, dtype=np.float32),
        store,
        chunks,
        bm25,
        RetrievalConfig(mode="Hybrid", rerank=False),
        k=3,
    )

    space_hit = next(hit for hit in hits if hit.chunk_index == 2)
    assert space_hit.lexical_rank == 1
    assert space_hit.dense_rank is None
    assert store.requested_k == [3]
    assert notes == []


def test_dense_mode_has_no_lexical_ranks():
    chunks = make_chunks()
    store = FakeStore([make_hit(chunks, 0, 0.9)])

    hits, _ = retrieve_candidates(
        "space exploration",
        np.zeros(3, dtype=np.float32),
        store,
        chunks,
        BM25Index(chunks),
        RetrievalConfig(mode="Dense", rerank=False),
        k=3,
    )

    assert all(hit.lexical_rank is None for hit in hits)


def test_rerank_failure_returns_fused_order_with_note():
    chunks = make_chunks()
    store = FakeStore([make_hit(chunks, 0, 0.9), make_hit(chunks, 1, 0.7)])

    hits, notes = retrieve_candidates(
        "machine learning",
        np.zeros(3, dtype=np.float32),
        store,
        chunks,
        BM25Index(chunks),
        RetrievalConfig(mode="Hybrid", rerank=True),
        k=2,
        reranker=ExplodingReranker(),
    )

    assert hits
    assert any("Reranker unavailable" in note for note in notes)


def test_fake_reranker_reorders_and_sets_scores():
    chunks = make_chunks()
    store = FakeStore([make_hit(chunks, 0, 0.9), make_hit(chunks, 1, 0.7)])

    hits, notes = retrieve_candidates(
        "climate",
        np.zeros(3, dtype=np.float32),
        store,
        chunks,
        BM25Index(chunks),
        RetrievalConfig(mode="Dense", rerank=True),
        k=2,
        reranker=ReversingReranker(),
    )

    assert hits[0].chunk_index == 1
    assert hits[0].rerank_score == 0.0
    assert notes == []


def test_no_lexical_matches_keeps_dense_results():
    chunks = make_chunks()
    store = FakeStore([make_hit(chunks, 0, 0.9)])

    hits, notes = retrieve_candidates(
        "zzzzzz",
        np.zeros(3, dtype=np.float32),
        store,
        chunks,
        BM25Index(chunks),
        RetrievalConfig(mode="Hybrid", rerank=False),
        k=3,
    )

    assert [hit.chunk_index for hit in hits] == [0]
    assert any("No keyword matches" in note for note in notes)
