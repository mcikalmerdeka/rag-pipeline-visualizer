"""Stage 1: index, retrieve, visualize, and inspect chunks."""

from __future__ import annotations

import hashlib
import logging

import streamlit as st

from .. import pipeline, runtime, session, ui
from ..config import ALL_SUPPORTED_EXTENSIONS
from ..documents import get_file_type, load_text, load_uploaded_file
from ..models import MissingAPIKeyError
from ..network import create_network_graph, find_semantic_neighbors
from ..retrieval import RetrievalConfig
from ..store import VectorStore
from ..visuals import (
    create_2d_plot,
    create_3d_plot,
    reduce_embeddings,
    transform_query,
)

logger = logging.getLogger(__name__)


def _text_fingerprint(text: str) -> str:
    return "text:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_fingerprint(uploaded_file) -> str:
    return "file:" + hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def _current_fingerprint(uploaded_file, manual_text: str) -> str:
    if uploaded_file is not None:
        return _file_fingerprint(uploaded_file)
    return _text_fingerprint(manual_text)


def _resolve_source(uploaded_file, manual_text: str):
    if uploaded_file is not None:
        digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        cache = st.session_state[session.FILE_CACHE]
        if digest not in cache:
            cache[digest] = load_uploaded_file(uploaded_file)
            st.session_state[session.FILE_CACHE] = cache
        return cache[digest], uploaded_file.name, f"file:{digest}"

    source_name = (
        st.session_state.get(session.SOURCE_MANUAL_NAME) or "manual_input.txt"
    )
    return load_text(manual_text, source_name), source_name, _text_fingerprint(manual_text)


def _build_index(embedding_key: str, uploaded_file, manual_text: str) -> None:
    if uploaded_file is None and not manual_text.strip():
        st.error("Add text or upload a document before building the index.")
        return
    if st.session_state[session.CHUNK_OVERLAP] >= st.session_state[session.CHUNK_SIZE]:
        st.error(
            "Chunk overlap must be smaller than chunk size. Lower the overlap "
            "or raise the chunk size."
        )
        return

    store = st.session_state.get(session.STORE)
    if store is None:
        store = VectorStore()
        st.session_state[session.STORE] = store

    try:
        with st.status("Building the index…", expanded=True) as status:
            status.update(label="Loading source…")
            documents, source_name, fingerprint = _resolve_source(
                uploaded_file, manual_text
            )
            signature = session.index_signature(
                fingerprint,
                embedding_key,
                st.session_state[session.CHUNK_SIZE],
                st.session_state[session.CHUNK_OVERLAP],
            )

            status.update(label="Loading the embedding model…")
            backend = runtime.get_embedding_backend(embedding_key)

            status.update(label="Chunking and embedding…")
            state = pipeline.build_index(
                documents,
                backend,
                st.session_state[session.CHUNK_SIZE],
                st.session_state[session.CHUNK_OVERLAP],
                embedding_key,
                source_name,
                signature,
            )

            status.update(label="Storing vectors…")
            session.reset_index()
            store = st.session_state[session.STORE]
            store.add(state.chunks, state.embeddings)
            st.session_state[session.INDEX_STATE] = state
            st.session_state[session.SOURCE_NAME] = source_name
            status.update(label="Index ready", state="complete")

        st.toast(f"Indexed {len(state.chunks)} chunks.")
        st.rerun()
    except MissingAPIKeyError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - show a setup error instead of a traceback
        logger.exception("Indexing failed")
        st.error(f"Could not build the index: {exc}")


def _run_query(embedding_key: str, query: str, k: int) -> None:
    if not query.strip():
        st.warning("Enter a query first.")
        return

    index_state = st.session_state.get(session.INDEX_STATE)
    store = st.session_state.get(session.STORE)
    if index_state is None or store is None:
        st.error("Build an index before searching.")
        return

    config = RetrievalConfig(
        mode=st.session_state[session.RETRIEVAL_MODE],
        rerank=st.session_state[session.RERANK_ENABLED],
    )
    reranker = None
    if config.rerank:
        try:
            reranker = runtime.get_reranker()
        except Exception:  # noqa: BLE001 - retrieval falls back to fused ranking
            logger.exception("Could not load the reranker")

    try:
        with st.status("Searching chunks…", expanded=False) as status:
            result = pipeline.retrieve(
                query,
                runtime.get_embedding_backend(embedding_key),
                store,
                index_state,
                config,
                k,
                reranker,
            )
            st.session_state[session.RETRIEVAL] = result
            st.session_state[session.PROMPT] = None
            st.session_state[session.GENERATION] = None
            status.update(label="Search complete", state="complete")
        st.rerun()
    except MissingAPIKeyError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - surface the provider message
        logger.exception("Retrieval failed")
        st.error(f"Search failed: {exc}")


def _get_reduction(index_state, method: str, components: int):
    cache = st.session_state[session.VISUAL_CACHE]
    key = (method, index_state.signature, components)
    if key not in cache:
        cache[key] = reduce_embeddings(index_state.embeddings, method, components)
        st.session_state[session.VISUAL_CACHE] = cache
    return cache[key]


def _chunk_label(chunk, index: int) -> str:
    filename = chunk.metadata.get("filename", "Unknown file")
    location = ""
    if chunk.metadata.get("page_number"):
        location = f" · page {chunk.metadata['page_number']}"
    elif chunk.metadata.get("section_number"):
        location = f" · section {chunk.metadata['section_number']}"
    return f"Chunk {index + 1} · {filename}{location}"


def _render_source_card(embedding_key: str):
    with st.container(border=True):
        st.subheader("Source")
        manual_text = st.text_area(
            "Text",
            key=session.SOURCE_TEXT,
            height=260,
            placeholder="Paste text here, or upload a document below…",
        )
        uploaded_file = st.file_uploader(
            "Or upload a document",
            type=ALL_SUPPORTED_EXTENSIONS,
            key="uploaded_file",
            help="PDF, DOCX, TXT, and images.",
        )
        if uploaded_file is not None and get_file_type(uploaded_file.name) == "image":
            st.image(uploaded_file, width="stretch")
        st.caption(
            "A selected file takes precedence over the text box. "
            "Supported: PDF, DOCX, TXT, and images."
        )
        if st.button(
            "Build index",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        ):
            _build_index(embedding_key, uploaded_file, manual_text or "")

    return uploaded_file, manual_text or ""


def _render_metrics(index_state) -> None:
    columns = st.columns(4)
    columns[0].metric("Chunks", len(index_state.chunks))
    columns[1].metric("Dimensions", index_state.embeddings.shape[1])
    columns[2].metric(
        "Embedding",
        "Local" if index_state.embedding_key.startswith("local:") else "OpenAI",
    )
    columns[3].metric(
        "Configured reduction", st.session_state[session.REDUCTION_METHOD]
    )


def _render_query(embedding_key: str, stale: bool) -> None:
    with st.container(border=True):
        st.subheader("Query")
        query = st.text_input(
            "Query",
            placeholder="What does the document say about…",
        )
        k = st.slider("Top results", 1, 10, key=session.TOP_K)
        st.caption(
            "Retrieval: "
            + ui.retrieval_config_label(
                st.session_state[session.RETRIEVAL_MODE],
                st.session_state[session.RERANK_ENABLED],
            )
        )
        if st.button(
            "Search chunks",
            type="primary",
            icon=":material/search:",
            width="stretch",
            disabled=stale,
        ):
            _run_query(embedding_key, query, k)

        if stale:
            st.warning(
                "The source or settings changed. Rebuild the index before searching."
            )

        retrieval = st.session_state.get(session.RETRIEVAL)
        if retrieval is not None:
            ui.render_retrieval_table(retrieval.hits)
            for note in retrieval.notes:
                st.caption(note)
            with st.expander("Source chunks", icon=":material/library_books:"):
                ui.render_source_groups(pipeline.group_sources(retrieval.hits))
        else:
            st.caption("Run a query to rank chunks and highlight them in the plots.")


def _render_visualization(index_state) -> None:
    st.subheader("Embedding space")
    mode = st.segmented_control(
        "View",
        ["3D map", "Semantic network", "2D connections"],
        key=session.VIZ_MODE,
        required=True,
    )
    mode = mode or "3D map"

    with st.expander("View settings", icon=":material/tune:"):
        st.slider("Neighbors", 2, 10, key=session.N_NEIGHBORS)
        st.slider(
            "Similarity threshold",
            0.0,
            1.0,
            step=0.05,
            key=session.SIMILARITY_THRESHOLD,
        )
        if mode == "Semantic network":
            st.selectbox(
                "Layout",
                ["spring", "circular", "kamada_kawai"],
                key=session.NETWORK_LAYOUT,
            )

    retrieval = st.session_state.get(session.RETRIEVAL)
    selected = [hit.chunk_index for hit in retrieval.hits] if retrieval else None
    similarities = (
        {hit.chunk_index: hit.similarity for hit in retrieval.hits}
        if retrieval
        else None
    )
    palette = ui.current_palette()

    if mode == "3D map":
        reduction = _get_reduction(
            index_state, st.session_state[session.REDUCTION_METHOD], 3
        )
        query_point = (
            transform_query(reduction, retrieval.query_embedding)
            if retrieval is not None
            else None
        )
        figure = create_3d_plot(
            reduction.reduced,
            index_state.chunks,
            selected,
            query_point,
            palette,
            similarities=similarities,
        )
        st.plotly_chart(figure, theme="streamlit", width="stretch")
        st.caption(
            f"{reduction.method_used} · neutral = indexed · "
            "amber = retrieved · cobalt diamond = query"
        )
        return

    neighbors = find_semantic_neighbors(
        index_state.embeddings,
        st.session_state[session.N_NEIGHBORS],
        st.session_state[session.SIMILARITY_THRESHOLD],
    )
    if mode == "Semantic network":
        if len(index_state.chunks) < 2:
            st.caption(
                "A network needs at least two chunks; showing a single node "
                "and no edges."
            )
        figure = create_network_graph(
            index_state.embeddings,
            index_state.chunks,
            neighbors,
            selected,
            st.session_state[session.NETWORK_LAYOUT],
            palette,
            similarities=similarities,
        )
        st.plotly_chart(figure, theme="streamlit", width="stretch")
        st.caption("Neutral = indexed · amber = retrieved · edges = similarity")
        return

    reduction = _get_reduction(
        index_state, st.session_state[session.REDUCTION_METHOD], 2
    )
    query_point = (
        transform_query(reduction, retrieval.query_embedding)
        if retrieval is not None
        else None
    )
    figure = create_2d_plot(
        reduction.reduced,
        index_state.chunks,
        neighbors,
        selected,
        query_point,
        palette,
        reduction.method_used,
        similarities=similarities,
    )
    st.plotly_chart(figure, theme="streamlit", width="stretch")
    st.caption(
        f"{reduction.method_used} · neutral = indexed · "
        "amber = retrieved · cobalt diamond = query"
    )


def _render_chunk_explorer(index_state) -> None:
    st.subheader("Chunk explorer")
    selected = st.selectbox(
        "Inspect a chunk",
        options=list(range(len(index_state.chunks))),
        format_func=lambda index: _chunk_label(index_state.chunks[index], index),
    )
    chunk = index_state.chunks[selected]
    st.text_area("Chunk content", chunk.text, height=150, disabled=True)
    ui.render_chunk_metadata(chunk.metadata)

    values = index_state.embeddings[selected][:16].tolist()
    st.bar_chart({"Embedding": values})
    st.caption("First 16 dimensions of the chunk embedding.")


def render(embedding_key: str) -> None:
    """Render the index and retrieval stage."""
    uploaded_file, manual_text = _render_source_card(embedding_key)
    index_state = st.session_state.get(session.INDEX_STATE)

    if index_state is None:
        with st.container(border=True):
            st.caption(
                "Build an index to unlock retrieval, visualization, prompting, "
                "generation, and chat."
            )
        return

    fingerprint = _current_fingerprint(uploaded_file, manual_text)
    st.session_state[session.SOURCE_FINGERPRINT] = fingerprint
    current_signature = session.index_signature(
        fingerprint,
        embedding_key,
        st.session_state[session.CHUNK_SIZE],
        st.session_state[session.CHUNK_OVERLAP],
    )
    stale = index_state.signature != current_signature

    _render_metrics(index_state)
    _render_query(embedding_key, stale)
    _render_visualization(index_state)
    _render_chunk_explorer(index_state)
