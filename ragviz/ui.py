"""Shared presentation helpers for the RAG visualizer."""

from __future__ import annotations

import streamlit as st

from .pipeline import IndexState, RetrievalResult, SourceGroup
from .store import RetrievalHit
from .visuals import VisualPalette

_LIGHT = VisualPalette(
    neutral="#94A3B8",
    retrieved="#B45309",
    query="#1D4ED8",
    edge="rgba(100,116,139,0.25)",
    text="#1C1917",
    grid="#DED9CF",
)
_DARK = VisualPalette(
    neutral="#64748B",
    retrieved="#FBBF24",
    query="#60A5FA",
    edge="rgba(148,163,184,0.25)",
    text="#F5F3EE",
    grid="#2E3440",
)

_FILE_ICONS = {
    "PDF": ":material/picture_as_pdf:",
    "WORD": ":material/description:",
    "TEXT": ":material/article:",
    "IMAGE": ":material/image:",
}


def current_palette() -> VisualPalette:
    """Return chart colors for the active Streamlit theme."""
    try:
        base = st.context.theme.base
    except Exception:  # noqa: BLE001 - theme context is optional
        base = "light"
    return _DARK if base == "dark" else _LIGHT


def file_icon(file_type: str) -> str:
    """Return a Material icon for a document type."""
    return _FILE_ICONS.get(str(file_type).upper(), ":material/insert_drive_file:")


def format_similarity(value: float) -> str:
    """Format a similarity score for display."""
    return f"{value:.3f}"


def retrieval_label(mode: str, reranked: bool) -> str:
    """Describe a completed retrieval result."""
    return f"{mode} · reranked" if reranked else mode


def retrieval_config_label(mode: str, rerank_enabled: bool) -> str:
    """Describe the configured retrieval behavior."""
    return f"{mode} · rerank {'on' if rerank_enabled else 'off'}"


def render_header_badges(
    index_state: IndexState | None,
    retrieval: RetrievalResult | None,
    embedding_label: str,
    effort: str,
    chat_turns: int = 0,
) -> None:
    """Render the status badges under the page title."""
    with st.container(horizontal=True):
        st.badge(
            f"GPT-6 Luna · {effort}",
            icon=":material/model_training:",
            color="blue",
        )
        st.badge(embedding_label, icon=":material/memory:", color="gray")
        if index_state is not None:
            dimensions = index_state.embeddings.shape[1]
            st.badge(
                f"{len(index_state.chunks)} chunks · {dimensions}D",
                icon=":material/dataset:",
                color="green",
            )
        else:
            st.badge("No index", icon=":material/database:", color="gray")

        if retrieval is not None:
            st.badge(
                retrieval_label(retrieval.mode, retrieval.reranked),
                icon=":material/search:",
                color="orange",
            )
        if chat_turns:
            st.badge(
                f"{chat_turns} chat turns",
                icon=":material/chat:",
                color="violet",
            )


def _source_location(group: SourceGroup) -> str:
    return group.page_range or group.section_range or "—"


def render_source_groups(groups: list[SourceGroup]) -> None:
    """Render a compact source table and per-file chunk previews."""
    if not groups:
        st.caption("No sources were returned for this retrieval.")
        return

    rows = [
        {
            "File": group.filename,
            "Type": group.file_type,
            "Location": _source_location(group),
            "Chunks": len(group.chunks),
        }
        for group in groups
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Chunks": st.column_config.NumberColumn("Chunks", format="%d"),
        },
    )

    for group in groups:
        label = (
            f"{file_icon(group.file_type)} {group.filename} · "
            f"{len(group.chunks)} chunk(s)"
        )
        with st.expander(label):
            for chunk in group.chunks:
                location = ""
                if chunk.metadata.get("page_number"):
                    location = f" · page {chunk.metadata['page_number']}"
                elif chunk.metadata.get("section_number"):
                    location = f" · section {chunk.metadata['section_number']}"
                st.caption(
                    f"Chunk {chunk.chunk_index + 1}{location} · "
                    f"similarity {format_similarity(chunk.similarity)}"
                )
                content = chunk.text
                if len(content) > 800:
                    content = content[:800] + "\n\n… (truncated)"
                st.text(content)


def render_retrieval_table(hits: list[RetrievalHit]) -> None:
    """Render the retrieval rank comparison table."""
    if not hits:
        st.caption("No chunks were retrieved.")
        return

    rows = []
    for rank, hit in enumerate(hits, start=1):
        metadata = hit.metadata
        location = "—"
        if metadata.get("page_number"):
            location = f"Page {metadata['page_number']}"
        elif metadata.get("section_number"):
            location = f"Section {metadata['section_number']}"
        preview = hit.text[:80] + ("…" if len(hit.text) > 80 else "")
        rows.append(
            {
                "Rank": rank,
                "Similarity": hit.similarity,
                "Dense": hit.dense_rank,
                "Keyword": hit.lexical_rank,
                "RRF": hit.fused_score,
                "Rerank": hit.rerank_score,
                "File": metadata.get("filename", "Unknown file"),
                "Location": location,
                "Preview": preview,
            }
        )

    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Similarity": st.column_config.NumberColumn("Similarity", format="%.3f"),
            "RRF": st.column_config.NumberColumn("RRF", format="%.4f"),
            "Rerank": st.column_config.NumberColumn("Rerank", format="%.4f"),
            "Preview": st.column_config.TextColumn("Preview", width="large"),
        },
    )


def render_chunk_metadata(metadata: dict) -> None:
    """Render the metadata caption for one chunk."""
    parts: list[str] = []
    if metadata.get("filename"):
        parts.append(f"File: {metadata['filename']}")
    if metadata.get("file_type"):
        parts.append(f"Type: {metadata['file_type']}")
    if metadata.get("page_number"):
        parts.append(f"Page: {metadata['page_number']}")
    if metadata.get("section_number"):
        parts.append(f"Section: {metadata['section_number']}")
    if metadata.get("chunk_index") is not None:
        parts.append(
            f"Chunk: {metadata['chunk_index'] + 1}/"
            f"{metadata.get('total_chunks', '?')}"
        )
    if parts:
        st.caption(" · ".join(parts))
