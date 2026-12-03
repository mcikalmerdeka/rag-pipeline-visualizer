"""Index, retrieval, prompt, and generation orchestration."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .chat import history_messages
from .config import DEFAULT_RETRIEVAL_K
from .documents import Chunk, LoadedDocument, chunk_documents, format_context
from .models import MODEL_LABEL, EmbeddingBackend
from .prompts import DEFAULT_SYSTEM_PROMPT, DOCUMENT_ONLY_INSTRUCTIONS
from .retrieval import (
    BM25Index,
    FlashRankReranker,
    RetrievalConfig,
    retrieve_candidates,
)
from .store import RetrievalHit, VectorStore


@dataclass
class IndexState:
    """Everything produced by one indexing run."""

    chunks: list[Chunk]
    embeddings: np.ndarray
    bm25: BM25Index
    signature: str
    embedding_key: str
    chunk_size: int
    chunk_overlap: int
    source_name: str


@dataclass
class RetrievalResult:
    """The query, its embedding, and the final ranked hits."""

    query: str
    k: int
    mode: str
    reranked: bool
    hits: list[RetrievalHit]
    query_embedding: np.ndarray
    notes: list[str] = field(default_factory=list)


@dataclass
class SourceGroup:
    """Retrieved chunks grouped by file for display."""

    filename: str
    file_type: str
    chunks: list[RetrievalHit]
    page_range: str | None = None
    section_range: str | None = None


@dataclass
class PromptBundle:
    """The exact prompt that will be sent to the model."""

    system_prompt: str
    context_text: str
    user_message: str
    token_estimate: int
    source_groups: list[SourceGroup]


@dataclass
class GenerationResult:
    """The answer plus the metadata the UI needs."""

    answer: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_label: str
    effort: str
    system_prompt: str
    user_message: str


def build_signature(
    source_fingerprint: str,
    embedding_key: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Hash everything that makes an index stale when changed."""
    raw = f"{source_fingerprint}|{embedding_key}|{chunk_size}|{chunk_overlap}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_index(
    documents: list[LoadedDocument],
    embedding_backend: EmbeddingBackend,
    chunk_size: int,
    chunk_overlap: int,
    embedding_key: str,
    source_name: str,
    signature: str,
) -> IndexState:
    """Chunk, embed, and build the lexical index."""
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    embeddings = np.asarray(
        embedding_backend.embed([chunk.text for chunk in chunks]),
        dtype=np.float32,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding output does not match the chunk count.")

    return IndexState(
        chunks=chunks,
        embeddings=embeddings,
        bm25=BM25Index(chunks),
        signature=signature,
        embedding_key=embedding_key,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        source_name=source_name,
    )


def retrieve(
    query: str,
    embedding_backend: EmbeddingBackend,
    store: VectorStore,
    index_state: IndexState,
    config: RetrievalConfig,
    k: int = DEFAULT_RETRIEVAL_K,
    reranker: FlashRankReranker | None = None,
) -> RetrievalResult:
    """Embed the query and retrieve fused, optionally reranked hits."""
    if not query.strip():
        raise ValueError("Enter a query to search the indexed chunks.")
    if not index_state.chunks:
        raise ValueError("The index is empty. Build an index first.")

    query_embedding = np.asarray(
        embedding_backend.embed([query])[0],
        dtype=np.float32,
    )
    hits, notes = retrieve_candidates(
        query,
        query_embedding,
        store,
        index_state.chunks,
        index_state.bm25,
        config,
        k,
        reranker=reranker,
    )
    reranked = bool(
        config.rerank
        and reranker is not None
        and any(hit.rerank_score is not None for hit in hits)
    )

    return RetrievalResult(
        query=query,
        k=k,
        mode=config.mode,
        reranked=reranked,
        hits=hits,
        query_embedding=query_embedding,
        notes=notes,
    )


def _range_label(values: set[int], singular: str, plural: str) -> str | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return f"{singular} {ordered[0]}"
    return f"{plural} {ordered[0]}-{ordered[-1]}"


def group_sources(hits: list[RetrievalHit]) -> list[SourceGroup]:
    """Group retrieved chunks by file with page/section ranges."""
    grouped: dict[str, dict[str, Any]] = {}
    for hit in hits:
        filename = str(hit.metadata.get("filename") or "Unknown file")
        entry = grouped.setdefault(
            filename,
            {
                "file_type": str(hit.metadata.get("file_type") or "Document"),
                "chunks": [],
                "pages": set(),
                "sections": set(),
            },
        )
        entry["chunks"].append(hit)
        page = hit.metadata.get("page_number")
        section = hit.metadata.get("section_number")
        if page is not None:
            entry["pages"].add(int(page))
        if section is not None:
            entry["sections"].add(int(section))

    groups: list[SourceGroup] = []
    for filename in sorted(grouped):
        entry = grouped[filename]
        groups.append(
            SourceGroup(
                filename=filename,
                file_type=entry["file_type"],
                chunks=entry["chunks"],
                page_range=_range_label(entry["pages"], "Page", "Pages"),
                section_range=_range_label(entry["sections"], "Section", "Sections"),
            )
        )
    return groups


def estimate_tokens(text: str) -> int:
    """Approximate token count for UI display."""
    return len(text) // 4


def build_prompt(
    query: str,
    hits: list[RetrievalHit],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> PromptBundle:
    """Build the exact document-grounded prompt."""
    context_text = format_context(hits)
    user_message = (
        f"{DOCUMENT_ONLY_INSTRUCTIONS}\n\n"
        f"Document context:\n{context_text}\n\n"
        f"Question: {query}"
    )
    return PromptBundle(
        system_prompt=system_prompt,
        context_text=context_text,
        user_message=user_message,
        token_estimate=estimate_tokens(system_prompt) + estimate_tokens(user_message),
        source_groups=group_sources(hits),
    )


def _response_text(response) -> str:
    text = getattr(response, "text", None)
    if text:
        return str(text)

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def _usage(response) -> tuple[int, int, int]:
    usage = getattr(response, "usage_metadata", None) or {}
    if usage:
        prompt = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        completion = usage.get("output_tokens", usage.get("completion_tokens", 0))
        total = usage.get("total_tokens", prompt + completion)
        return int(prompt), int(completion), int(total)

    token_usage = (getattr(response, "response_metadata", None) or {}).get(
        "token_usage", {}
    )
    prompt = token_usage.get("prompt_tokens", 0)
    completion = token_usage.get("completion_tokens", 0)
    total = token_usage.get("total_tokens", prompt + completion)
    return int(prompt), int(completion), int(total)


def generate(
    prompt: PromptBundle,
    model: BaseChatModel,
    effort: str,
    history: list[dict[str, str]] | None = None,
) -> GenerationResult:
    """Call GPT-6 Luna with optional conversation history."""
    messages = [SystemMessage(content=prompt.system_prompt)]
    messages.extend(history_messages(history or []))
    messages.append(HumanMessage(content=prompt.user_message))

    response = model.invoke(messages)
    prompt_tokens, completion_tokens, total_tokens = _usage(response)

    return GenerationResult(
        answer=_response_text(response),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        model_label=MODEL_LABEL,
        effort=effort,
        system_prompt=prompt.system_prompt,
        user_message=prompt.user_message,
    )
