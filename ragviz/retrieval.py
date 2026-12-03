"""Hybrid retrieval: BM25, reciprocal rank fusion, and reranking."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace

import numpy as np
from rank_bm25 import BM25Okapi

from .config import (
    CANDIDATE_MULTIPLIER,
    MIN_CANDIDATES,
    RERANK_CACHE_DIR,
    RERANK_MODEL,
    RRF_K,
)
from .documents import Chunk
from .store import RetrievalHit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalConfig:
    """User-selected retrieval behavior."""

    mode: str = "Hybrid"
    rerank: bool = True


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def candidate_count(k: int, total: int) -> int:
    """Return how many candidates to fetch before fusion/reranking."""
    if total <= 0:
        return 0
    return min(max(k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES), total)


class BM25Index:
    """Keyword index over the indexed chunks."""

    def __init__(self, chunks: list[Chunk]):
        tokenized = [_tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return positive-score chunks, best first."""
        if self._bm25 is None or not query.strip():
            return []

        scores = self._bm25.get_scores(_tokenize(query))
        ranked = np.argsort(scores)[::-1]
        results: list[tuple[int, float]] = []
        for index in ranked:
            score = float(scores[index])
            if score <= 0:
                break
            results.append((int(index), score))
            if len(results) >= k:
                break
        return results


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    rrf_k: int = RRF_K,
) -> dict[int, float]:
    """Fuse ranked chunk-index lists with Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_index in enumerate(ranking, start=1):
            scores[chunk_index] = scores.get(chunk_index, 0.0) + 1.0 / (rrf_k + rank)
    return scores


class FlashRankReranker:
    """Lightweight ONNX cross-encoder reranker."""

    def __init__(self, model_name: str = RERANK_MODEL):
        self._model_name = model_name
        self._ranker = None

    def _load(self):
        if self._ranker is None:
            from flashrank import Ranker

            RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=self._model_name,
                cache_dir=str(RERANK_CACHE_DIR),
            )
        return self._ranker

    def rerank(
        self,
        query: str,
        hits: list[RetrievalHit],
        top_k: int,
    ) -> list[RetrievalHit]:
        """Reorder candidate hits by cross-encoder relevance."""
        if len(hits) < 2:
            return hits[:top_k]

        from flashrank import RerankRequest

        passages = [
            {"id": position, "text": hit.text}
            for position, hit in enumerate(hits)
        ]
        results = self._load().rerank(RerankRequest(query=query, passages=passages))

        reranked: list[RetrievalHit] = []
        for result in results:
            position = int(result["id"])
            reranked.append(
                replace(hits[position], rerank_score=float(result["score"]))
            )
        return reranked[:top_k]


def retrieve_candidates(
    query: str,
    query_embedding: np.ndarray,
    store,
    chunks: list[Chunk],
    bm25: BM25Index,
    config: RetrievalConfig,
    k: int,
    reranker: FlashRankReranker | None = None,
) -> tuple[list[RetrievalHit], list[str]]:
    """Retrieve, fuse, and optionally rerank candidates.

    Returns the top ``k`` hits and human-readable notes for the UI.
    """
    if config.mode not in {"Dense", "Hybrid"}:
        raise ValueError(f"Unknown retrieval mode: {config.mode}")

    total = len(chunks)
    if total == 0:
        return [], ["No chunks are indexed."]

    limit = candidate_count(k, total)
    dense_hits = store.query(query_embedding, limit)
    dense_order = [hit.chunk_index for hit in dense_hits]
    dense_positions = {index: rank for rank, index in enumerate(dense_order, start=1)}
    notes: list[str] = []

    if config.mode == "Dense" or bm25 is None:
        if config.mode == "Hybrid" and bm25 is None:
            notes.append("Keyword index unavailable; using dense results only.")
        ordered = [
            replace(
                hit,
                dense_rank=rank,
                lexical_rank=None,
                fused_score=hit.similarity,
            )
            for rank, hit in enumerate(dense_hits, start=1)
        ]
    else:
        lexical_pairs = bm25.search(query, limit)
        lexical_order = [index for index, _ in lexical_pairs]
        lexical_positions = {
            index: rank for rank, index in enumerate(lexical_order, start=1)
        }
        if not lexical_order:
            notes.append("No keyword matches; using dense results only.")

        scores = reciprocal_rank_fusion([dense_order, lexical_order])
        by_index = {hit.chunk_index: hit for hit in dense_hits}
        for index in lexical_order:
            if index not in by_index:
                chunk = chunks[index]
                by_index[index] = RetrievalHit(
                    chunk_index=index,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    similarity=0.0,
                )

        ordered = [
            replace(
                hit,
                dense_rank=dense_positions.get(index),
                lexical_rank=lexical_positions.get(index),
                fused_score=score,
            )
            for index, score in scores.items()
            if (hit := by_index.get(index)) is not None
        ]
        ordered.sort(
            key=lambda hit: (hit.fused_score, hit.similarity, -hit.chunk_index),
            reverse=True,
        )

    if config.rerank:
        if reranker is None:
            notes.append("Reranker unavailable; showing fused ranking.")
        elif len(ordered) >= 2:
            try:
                ordered = reranker.rerank(query, ordered, k)
            except Exception:
                logger.exception("Reranking failed; using fused order")
                notes.append("Reranker unavailable; showing fused ranking.")

    return ordered[:k], notes
