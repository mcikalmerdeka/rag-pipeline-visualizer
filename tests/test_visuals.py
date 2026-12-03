"""Reduction, scatter plots, and the semantic network."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

import ragviz.visuals as visuals
from ragviz.documents import Chunk
from ragviz.network import create_network_graph, find_semantic_neighbors
from ragviz.visuals import (
    VisualPalette,
    chunk_hover,
    create_2d_plot,
    create_3d_plot,
    reduce_embeddings,
    transform_query,
)

PALETTE = VisualPalette(
    neutral="#64748B",
    retrieved="#B45309",
    query="#1D4ED8",
    edge="rgba(100,116,139,0.25)",
    text="#1C1917",
    grid="#DED9CF",
)


def make_chunks() -> list[Chunk]:
    return [
        Chunk("alpha chunk", {"filename": "a.txt", "chunk_index": 0}),
        Chunk("beta chunk", {"filename": "b.txt", "chunk_index": 1}),
        Chunk("gamma chunk", {"filename": "c.txt", "chunk_index": 2}),
    ]


def test_pca_output_shape_and_padding():
    embeddings = np.random.default_rng(0).normal(size=(4, 6)).astype(np.float32)

    result = reduce_embeddings(embeddings, method="PCA", n_components=3)

    assert result.reduced.shape == (4, 3)
    assert result.method_used == "PCA"


def test_single_sample_is_padded():
    result = reduce_embeddings(np.ones((1, 6), dtype=np.float32), method="PCA", n_components=3)

    assert result.reduced.shape == (1, 3)
    assert np.allclose(result.reduced, 0.0)


def test_query_transform_uses_the_fitted_reducer():
    embeddings = np.random.default_rng(1).normal(size=(5, 6)).astype(np.float32)
    result = reduce_embeddings(embeddings, method="PCA", n_components=3)
    query = np.ones(6, dtype=np.float32)

    projected = transform_query(result, query)

    expected = result.reducer.transform([query])[0]
    assert projected.shape == (3,)
    assert np.allclose(projected, expected)


def test_umap_failure_falls_back_to_pca(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("umap unavailable")

    monkeypatch.setattr(visuals, "_build_umap", explode)
    embeddings = np.random.default_rng(2).normal(size=(5, 6)).astype(np.float32)

    result = reduce_embeddings(embeddings, method="UMAP", n_components=2)

    assert result.method_used == "PCA"
    assert result.reduced.shape == (5, 2)


def test_two_samples_use_pca_for_umap():
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    result = reduce_embeddings(embeddings, method="UMAP", n_components=2)

    assert result.method_used == "PCA"
    assert result.reduced.shape == (2, 2)


def test_neighbor_threshold_filters_edges():
    embeddings = np.array(
        [[1.0, 0.0], [0.999, 0.001], [0.0, 1.0]],
        dtype=np.float32,
    )

    strict = find_semantic_neighbors(embeddings, n_neighbors=2, similarity_threshold=0.9999)
    loose = find_semantic_neighbors(embeddings, n_neighbors=2, similarity_threshold=0.5)

    assert strict[2] == []
    assert loose[0]


def test_hover_escapes_user_controlled_html():
    chunk = Chunk(
        "hello <script>alert(1)</script>",
        {"filename": "<b>report.html</b>"},
    )

    hover = chunk_hover(0, chunk)

    assert "&lt;b&gt;" in hover
    assert "<script>" not in hover


def test_3d_hover_includes_retrieved_similarity():
    embeddings = np.random.default_rng(4).normal(size=(3, 6)).astype(np.float32)
    result = reduce_embeddings(embeddings, method="PCA", n_components=3)

    figure = create_3d_plot(
        result.reduced,
        make_chunks(),
        [0],
        None,
        PALETTE,
        similarities={0: 0.876},
    )

    assert "0.876" in figure.data[0].hovertext[0]


def test_figures_are_plotly_figures():
    embeddings = np.random.default_rng(3).normal(size=(3, 6)).astype(np.float32)
    result = reduce_embeddings(embeddings, method="PCA", n_components=3)
    result_2d = reduce_embeddings(embeddings, method="PCA", n_components=2)
    chunks = make_chunks()
    neighbors = find_semantic_neighbors(embeddings, n_neighbors=2, similarity_threshold=0.0)

    figure_3d = create_3d_plot(
        result.reduced, chunks, [0], np.zeros(3, dtype=np.float32), PALETTE
    )
    figure_2d = create_2d_plot(
        result_2d.reduced,
        chunks,
        neighbors,
        [0],
        np.zeros(2, dtype=np.float32),
        PALETTE,
        "PCA",
    )
    network = create_network_graph(
        embeddings, chunks, neighbors, [0], "spring", PALETTE
    )

    assert isinstance(figure_3d, go.Figure)
    assert isinstance(figure_2d, go.Figure)
    assert isinstance(network, go.Figure)
