"""Semantic neighbor discovery and network graph rendering."""

from __future__ import annotations

import networkx as nx
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics.pairwise import cosine_similarity

from .visuals import VisualPalette, chunk_hover


def find_semantic_neighbors(
    embeddings: np.ndarray,
    n_neighbors: int = 5,
    similarity_threshold: float = 0.3,
) -> dict[int, list[tuple[int, float]]]:
    """Return each chunk's nearest neighbors above the similarity threshold."""
    array = np.asarray(embeddings, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0:
        return {}

    similarities = cosine_similarity(array)
    neighbors: dict[int, list[tuple[int, float]]] = {}

    for index in range(len(array)):
        scores = similarities[index].copy()
        scores[index] = -1.0
        top_indices = np.argsort(scores)[::-1][:n_neighbors]
        matches: list[tuple[int, float]] = []
        for neighbor_index in top_indices:
            score = float(scores[neighbor_index])
            if score >= similarity_threshold:
                matches.append((int(neighbor_index), score))
        neighbors[index] = matches

    return neighbors


def _layout(graph: nx.Graph, layout_algorithm: str) -> dict:
    if len(graph) < 2:
        return {0: (0.0, 0.0)}
    if layout_algorithm == "circular":
        return nx.circular_layout(graph)
    if layout_algorithm == "kamada_kawai":
        return nx.kamada_kawai_layout(graph)
    return nx.spring_layout(graph, k=2, iterations=50, seed=42)


def create_network_graph(
    embeddings: np.ndarray,
    chunks: list,
    neighbors: dict[int, list[tuple[int, float]]],
    selected_indices: list[int] | None = None,
    layout_algorithm: str = "spring",
    palette: VisualPalette | None = None,
    similarities: dict[int, float] | None = None,
) -> go.Figure:
    """Create a network graph of chunks connected by similarity."""
    palette = palette or VisualPalette(
        "#64748B", "#B45309", "#1D4ED8", "rgba(100,116,139,0.25)", "#1C1917", "#DED9CF"
    )
    graph = nx.Graph()
    graph.add_nodes_from(range(len(chunks)))

    for node, node_neighbors in neighbors.items():
        for neighbor_index, similarity in node_neighbors:
            if node < neighbor_index:
                graph.add_edge(node, neighbor_index, weight=similarity)

    positions = _layout(graph, layout_algorithm)
    scale = 500.0
    positions = {
        node: (float(position[0]) * scale, float(position[1]) * scale)
        for node, position in positions.items()
    }

    edge_weights = [data.get("weight", 0.5) for _, _, data in graph.edges(data=True)]
    max_weight = max(edge_weights) if edge_weights else 1.0

    figure = go.Figure()
    for start, end, data in graph.edges(data=True):
        weight = float(data.get("weight", 0.5))
        opacity = 0.15 + 0.55 * (weight / max_weight if max_weight else 0.0)
        figure.add_trace(
            go.Scatter(
                x=[positions[start][0], positions[end][0]],
                y=[positions[start][1], positions[end][1]],
                mode="lines",
                line=dict(
                    width=0.75 + 2.0 * (weight / max_weight if max_weight else 0.0),
                    color=palette.edge,
                ),
                opacity=opacity,
                hoverinfo="skip",
                showlegend=False,
            )
        )

    selected = set(selected_indices or [])
    colors = [palette.retrieved if index in selected else palette.neutral for index in range(len(chunks))]
    sizes = [16 if index in selected else 11 for index in range(len(chunks))]

    hover = []
    for index, chunk in enumerate(chunks):
        neighbor_lines = [
            f"C{neighbor_index} ({similarity:.2f})"
            for neighbor_index, similarity in neighbors.get(index, [])[:3]
        ]
        extra = ""
        if similarities and index in similarities:
            extra = f" · similarity {similarities[index]:.3f}"
        if neighbor_lines:
            extra += "<br>Neighbors: " + ", ".join(neighbor_lines)
        hover.append(chunk_hover(index, chunk, extra=extra))

    figure.add_trace(
        go.Scatter(
            x=[positions[index][0] for index in range(len(chunks))],
            y=[positions[index][1] for index in range(len(chunks))],
            mode="markers+text",
            text=[f"C{index}" for index in range(len(chunks))],
            textposition="top center",
            textfont=dict(size=9, color=palette.text),
            marker=dict(
                size=sizes,
                color=colors,
                opacity=0.9,
                line=dict(color=palette.text, width=1),
            ),
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
        )
    )

    figure.update_layout(
        title=dict(
            text="Semantic network: chunks connected by similarity",
            font=dict(size=15, color=palette.text),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette.text),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        height=650,
        margin=dict(l=10, r=10, t=50, b=10),
        showlegend=False,
        hovermode="closest",
    )
    return figure
