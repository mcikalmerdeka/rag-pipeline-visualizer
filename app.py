"""RAG Pipeline Visualizer — single Streamlit entry point."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from ragviz import session, ui
from ragviz.config import load_sample_texts
from ragviz.logging_config import setup_logger
from ragviz.models import EMBEDDING_MODELS
from ragviz.store import VectorStore
from ragviz.views import about, augment, chat, generate, index

load_dotenv()
setup_logger()

st.set_page_config(
    page_title="RAG Pipeline Visualizer",
    page_icon=":material/query_stats:",
    layout="wide",
)

session.init_session_state()
if st.session_state[session.STORE] is None:
    st.session_state[session.STORE] = VectorStore()


@st.dialog("Reset session")
def confirm_reset() -> None:
    """Confirm the full session reset."""
    st.warning(
        "This clears the index, retrieval results, prompts, answers, and chat "
        "history for this session."
    )
    left, right = st.columns(2)
    if left.button("Reset everything", type="primary", width="stretch"):
        session.clear_session()
        st.rerun()
    if right.button("Cancel", width="stretch"):
        st.rerun()


def load_sample(label: str, text: str) -> None:
    """Load a sample into the source editor before the next render."""
    sample_name = f"{label.replace(' ', '_')}.txt"
    st.session_state[session.SOURCE_TEXT] = text
    st.session_state[session.SOURCE_NAME] = sample_name
    st.session_state[session.SOURCE_MANUAL_NAME] = sample_name
    session.reset_index()


def render_sidebar() -> None:
    """Render global setup controls."""
    with st.sidebar:
        st.header("Configuration")

        st.selectbox(
            "Embedding model",
            options=list(EMBEDDING_MODELS),
            format_func=lambda key: EMBEDDING_MODELS[key].label,
            key=session.EMBEDDING_CHOICE,
            on_change=session.reset_index,
            help="Local MiniLM is free and offline; OpenAI 3-large needs a key.",
        )
        st.slider(
            "Chunk size (characters)",
            min_value=200,
            max_value=2000,
            step=100,
            key=session.CHUNK_SIZE,
            help="Characters per chunk before overlap.",
        )
        st.slider(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=400,
            step=20,
            key=session.CHUNK_OVERLAP,
        )
        st.selectbox(
            "Reduction method",
            ["PCA", "UMAP"],
            key=session.REDUCTION_METHOD,
            help="How embeddings are projected into 2D or 3D.",
        )

        st.divider()
        st.subheader("Retrieval")
        st.segmented_control(
            "Mode",
            ["Dense", "Hybrid"],
            key=session.RETRIEVAL_MODE,
            required=True,
        )
        st.toggle(
            "Rerank results",
            key=session.RERANK_ENABLED,
            help="Use the FlashRank cross-encoder on the top candidates.",
        )
        st.caption(
            "Hybrid combines semantic and keyword search; reranking reorders "
            "the top candidates."
        )

        st.divider()
        st.subheader("Sample texts")
        samples = load_sample_texts()
        if samples:
            if st.session_state.get(session.SAMPLE_CHOICE) not in samples:
                st.session_state[session.SAMPLE_CHOICE] = next(iter(samples))
            choice = st.selectbox(
                "Sample",
                list(samples),
                key=session.SAMPLE_CHOICE,
            )
            st.button(
                "Load sample",
                icon=":material/download:",
                width="stretch",
                on_click=load_sample,
                args=(choice, samples[choice]),
            )
        else:
            st.caption("No sample texts found in `data/`.")

        st.divider()
        if st.button(
            "Reset session",
            icon=":material/restart_alt:",
            type="tertiary",
            width="stretch",
        ):
            confirm_reset()

        with st.expander("About", icon=":material/info:"):
            about.render()


render_sidebar()

st.title("RAG Pipeline Visualizer")
st.caption(
    "Trace indexing, retrieval, augmentation, generation, and cited chat in one place."
)

embedding_key = st.session_state[session.EMBEDDING_CHOICE]
ui.render_header_badges(
    st.session_state.get(session.INDEX_STATE),
    st.session_state.get(session.RETRIEVAL),
    EMBEDDING_MODELS[embedding_key].label,
    st.session_state[session.EFFORT],
    (len(st.session_state.get(session.MESSAGES, [])) + 1) // 2,
)

stage = st.segmented_control(
    "Pipeline stage",
    session.STAGES,
    key=session.STAGE,
    required=True,
    label_visibility="collapsed",
)
stage = stage or session.STAGES[0]

if stage == session.STAGES[0]:
    index.render(embedding_key)
elif stage == session.STAGES[1]:
    augment.render()
elif stage == session.STAGES[2]:
    generate.render()
elif stage == session.STAGES[3]:
    chat.render(embedding_key)

st.caption(
    "Session-only index · GPT-6 Luna · Dense + BM25 + RRF · FlashRank reranking"
)
