"""Dimensionality reduction and Plotly scatter figures."""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VisualPalette:
    """Theme colors passed in by the UI layer."""

    neutral: str
    retrieved: str
    query: str
    edge: str
    text: str
    grid: str


@dataclass
class ReductionResult:
    """A fitted reducer and its chunk projection."""

    reduced: np.ndarray
    reducer: Any
    method_used: str


class _ZeroReducer:
    """Fallback projection for a single sample, where PCA is undefined."""

    def transform(self, values) -> np.ndarray:
        return np.zeros((len(values), 1), dtype=np.float32)


def _build_umap(n_components: int, n_samples: int):
    import umap

    return umap.UMAP(
        n_components=n_components,
        random_state=42,
        n_neighbors=min(15, max(2, n_samples - 1)),
    )


def reduce_embeddings(
    embeddings: np.ndarray,
    method: str = "PCA",
    n_components: int = 3,
) -> ReductionResult:
    """Fit a reducer on the chunk embeddings and pad the output."""
    array = np.asarray(embeddings, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    n_samples = array.shape[0]
    if n_samples == 1:
        return ReductionResult(
            reduced=np.zeros((1, n_components), dtype=np.float32),
            reducer=_ZeroReducer(),
            method_used="PCA",
        )

    actual_components = min(n_components, n_samples)
    method_upper = method.upper()

    if method_upper == "UMAP" and n_samples >= 3:
        try:
            reducer = _build_umap(actual_components, n_samples)
            reduced = reducer.fit_transform(array)
            used = "UMAP"
        except Exception:
            logger.exception("UMAP failed; falling back to PCA")
            reducer = PCA(n_components=actual_components, random_state=42)
            reduced = reducer.fit_transform(array)
            used = "PCA"
    else:
        reducer = PCA(n_components=actual_components, random_state=42)
        reduced = reducer.fit_transform(array)
        used = "PCA"

    reduced = np.asarray(reduced, dtype=np.float32)
    if reduced.shape[1] < n_components:
        padding = np.zeros(
            (n_samples, n_components - reduced.shape[1]), dtype=np.float32
        )
        reduced = np.hstack([reduced, padding])

    return ReductionResult(reduced=reduced, reducer=reducer, method_used=used)


def transform_query(
    reduction: ReductionResult,
    query_embedding: np.ndarray,
) -> np.ndarray:
    """Project the query with the reducer fitted on the chunks."""
    vector = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
    projected = np.asarray(reduction.reducer.transform(vector), dtype=np.float32)
    target_width = reduction.reduced.shape[1]
    if projected.shape[1] < target_width:
        padding = np.zeros(
            (1, target_width - projected.shape[1]), dtype=np.float32
        )
        projected = np.hstack([projected, padding])
    return projected[0]


def _similarity_extra(
    index: int,
    similarities: dict[int, float] | None,
) -> str:
    if similarities and index in similarities:
        return f" · similarity {similarities[index]:.3f}"
    return ""


def chunk_hover(index: int, chunk, extra: str = "") -> str:
    metadata = getattr(chunk, "metadata", {}) or {}
    filename = html.escape(str(metadata.get("filename", "Unknown file")))
    location = ""
    if metadata.get("page_number"):
        location = f" · page {metadata['page_number']}"
    elif metadata.get("section_number"):
        location = f" · section {metadata['section_number']}"
    text = html.escape(str(getattr(chunk, "text", str(chunk))))
    preview = text[:80] + ("…" if len(text) > 80 else "")
    return f"<b>Chunk {index}</b> · {filename}{location}<br>{preview}{extra}"


def create_3d_plot(
    reduced_embeddings: np.ndarray,
    chunks: list,
    selected_indices: list[int] | None = None,
    query_point: np.ndarray | None = None,
    palette: VisualPalette | None = None,
    similarities: dict[int, float] | None = None,
) -> go.Figure:
    """Create a theme-aware 3D scatter of the embedding space."""
    palette = palette or VisualPalette(
        "#64748B", "#B45309", "#1D4ED8", "rgba(100,116,139,0.25)", "#1C1917", "#DED9CF"
    )
    reduced = np.asarray(reduced_embeddings, dtype=np.float32)
    if reduced.shape[1] < 3:
        reduced = np.hstack(
            [reduced, np.zeros((reduced.shape[0], 3 - reduced.shape[1]), dtype=np.float32)]
        )

    selected = set(selected_indices or [])
    colors = [palette.retrieved if index in selected else palette.neutral for index in range(len(chunks))]
    sizes = [12 if index in selected else 8 for index in range(len(chunks))]
    hover = [
        chunk_hover(index, chunk, extra=_similarity_extra(index, similarities))
        for index, chunk in enumerate(chunks)
    ]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter3d(
            x=reduced[:, 0],
            y=reduced[:, 1],
            z=reduced[:, 2],
            mode="markers+text",
            marker=dict(
                size=sizes,
                color=colors,
                opacity=0.85,
                line=dict(color=palette.text, width=0.5),
            ),
            text=[f"C{index}" for index in range(len(chunks))],
            textposition="top center",
            textfont=dict(size=9, color=palette.text),
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
        )
    )

    if query_point is not None:
        point = np.asarray(query_point, dtype=np.float32).reshape(-1)
        figure.add_trace(
            go.Scatter3d(
                x=[point[0]],
                y=[point[1]],
                z=[point[2]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=palette.query,
                    symbol="diamond",
                    line=dict(color=palette.text, width=2),
                ),
                hovertext="Query point",
                hovertemplate="<b>Query</b><extra></extra>",
                showlegend=False,
            )
        )

    axis = dict(
        backgroundcolor="rgba(0,0,0,0)",
        gridcolor=palette.grid,
        zerolinecolor=palette.grid,
    )
    figure.update_layout(
        scene=dict(
            xaxis=dict(title="Dimension 1", **axis),
            yaxis=dict(title="Dimension 2", **axis),
            zaxis=dict(title="Dimension 3", **axis),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette.text),
        height=650,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=False,
        hovermode="closest",
    )
    return figure


def create_2d_plot(
    reduced_embeddings: np.ndarray,
    chunks: list,
    neighbors: dict[int, list[tuple[int, float]]],
    selected_indices: list[int] | None = None,
    query_point: np.ndarray | None = None,
    palette: VisualPalette | None = None,
    method_label: str = "PCA",
    similarities: dict[int, float] | None = None,
) -> go.Figure:
    """Create a 2D scatter with semantic connection lines."""
    palette = palette or VisualPalette(
        "#64748B", "#B45309", "#1D4ED8", "rgba(100,116,139,0.25)", "#1C1917", "#DED9CF"
    )
    reduced = np.asarray(reduced_embeddings, dtype=np.float32)
    if reduced.shape[1] < 2:
        reduced = np.hstack(
            [reduced, np.zeros((reduced.shape[0], 2 - reduced.shape[1]), dtype=np.float32)]
        )

    figure = go.Figure()
    for node, node_neighbors in neighbors.items():
        for neighbor_index, similarity in node_neighbors:
            if node >= neighbor_index:
                continue
            figure.add_trace(
                go.Scatter(
                    x=[reduced[node, 0], reduced[neighbor_index, 0]],
                    y=[reduced[node, 1], reduced[neighbor_index, 1]],
                    mode="lines",
                    line=dict(
                        width=0.5 + similarity,
                        color=palette.edge,
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    selected = set(selected_indices or [])
    colors = [palette.retrieved if index in selected else palette.neutral for index in range(len(chunks))]
    sizes = [12 if index in selected else 8 for index in range(len(chunks))]
    hover = [
        chunk_hover(index, chunk, extra=_similarity_extra(index, similarities))
        for index, chunk in enumerate(chunks)
    ]

    figure.add_trace(
        go.Scatter(
            x=reduced[:, 0],
            y=reduced[:, 1],
            mode="markers+text",
            marker=dict(
                size=sizes,
                color=colors,
                opacity=0.85,
                line=dict(color=palette.text, width=0.5),
            ),
            text=[f"C{index}" for index in range(len(chunks))],
            textposition="top center",
            textfont=dict(size=9, color=palette.text),
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
        )
    )

    if query_point is not None:
        point = np.asarray(query_point, dtype=np.float32).reshape(-1)
        figure.add_trace(
            go.Scatter(
                x=[point[0]],
                y=[point[1]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=palette.query,
                    symbol="diamond",
                    line=dict(color=palette.text, width=2),
                ),
                hovertext="Query point",
                hovertemplate="<b>Query</b><extra></extra>",
                showlegend=False,
            )
        )

    figure.update_layout(
        title=dict(
            text=f"2D embedding space ({method_label}) with semantic connections",
            font=dict(size=15, color=palette.text),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette.text),
        xaxis=dict(
            title="Dimension 1",
            gridcolor=palette.grid,
            zerolinecolor=palette.grid,
        ),
        yaxis=dict(
            title="Dimension 2",
            gridcolor=palette.grid,
            zerolinecolor=palette.grid,
            scaleanchor="x",
            scaleratio=1,
        ),
        height=650,
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
        hovermode="closest",
    )
    return figure
