"""Session-scoped Chroma dense store."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import chromadb
import numpy as np

from .config import DEFAULT_RETRIEVAL_K
from .documents import Chunk

_COLLECTION_PREFIX = "ragviz_chunks"

logger = logging.getLogger(__name__)


@dataclass
class RetrievalHit:
    """One retrieved chunk with dense and hybrid rank metadata."""

    chunk_index: int
    text: str
    metadata: dict[str, Any]
    similarity: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only scalar values Chroma can store."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


class VectorStore:
    """Ephemeral Chroma collection for one browser session."""

    def __init__(self, collection_name: str | None = None):
        self._client = chromadb.EphemeralClient()
        # EphemeralClient is process-wide, so every session needs its own
        # collection; otherwise one browser session deletes another's index.
        self._collection_name = collection_name or f"{_COLLECTION_PREFIX}_{uuid4().hex}"
        self._collection = self._create_collection()

    def _create_collection(self):
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:  # noqa: BLE001 - deleting an absent collection is harmless
            logger.debug("No existing collection %s to delete", self._collection_name)
        return self._client.create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        """Embed and store chunks. Returns the number of chunks added."""
        if not chunks:
            raise ValueError("No chunks to add to the vector store.")

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Embeddings must be a 2D array matching the chunk count.")

        # Metadata is authoritative for chunk_index; IDs mirror it so the
        # Chroma registry stays debuggable and matches the spec contract.
        ids = [
            f"chunk_{chunk.metadata.get('chunk_index', index)}"
            for index, chunk in enumerate(chunks)
        ]
        self._collection.add(
            ids=ids,
            documents=[chunk.text for chunk in chunks],
            embeddings=matrix.tolist(),
            metadatas=[_sanitize_metadata(chunk.metadata) for chunk in chunks],
        )
        return len(chunks)

    def query(
        self,
        query_embedding: np.ndarray,
        k: int = DEFAULT_RETRIEVAL_K,
    ) -> list[RetrievalHit]:
        """Return the nearest chunks by cosine similarity."""
        count = self.count()
        if count == 0:
            raise ValueError("The vector store is empty. Index documents first.")

        limit = max(1, min(k, count))
        vector = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        results = self._collection.query(
            query_embeddings=[vector.tolist()],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]

        hits: list[RetrievalHit] = []
        for rank, (text, metadata, distance) in enumerate(
            zip(documents[0], metadatas[0], distances[0]), start=1
        ):
            metadata = metadata or {}
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            chunk_index = metadata.get("chunk_index")
            hits.append(
                RetrievalHit(
                    chunk_index=int(chunk_index) if chunk_index is not None else rank - 1,
                    text=str(text),
                    metadata=dict(metadata),
                    similarity=similarity,
                    dense_rank=rank,
                    fused_score=similarity,
                )
            )
        return hits

    def reset(self) -> None:
        """Delete and recreate the collection."""
        self._collection = self._create_collection()

    def count(self) -> int:
        """Return the number of stored chunks."""
        return int(self._collection.count())
