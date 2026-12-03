"""Stage 4: cited conversational chat over the indexed documents."""

from __future__ import annotations

import logging

import streamlit as st

from .. import pipeline, runtime, session, ui
from ..chat import ChatMessage, condense_question
from ..config import CONDENSE_EFFORT, get_api_key
from ..prompts import SUGGESTED_QUESTIONS
from ..retrieval import RetrievalConfig

logger = logging.getLogger(__name__)


def _go_to_index() -> None:
    st.session_state[session.STAGE] = session.STAGES[0]


def _message_content(message) -> str:
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return message.content


def _message_role(message) -> str:
    if isinstance(message, dict):
        return str(message.get("role", "assistant"))
    return message.role


def _message_sources(message) -> list:
    if isinstance(message, dict):
        return list(message.get("sources") or [])
    return list(message.sources or [])


def _message_value(message, name: str, default=None):
    if isinstance(message, dict):
        return message.get(name, default)
    return getattr(message, name, default)


def _process_prompt(prompt_text: str, embedding_key: str) -> None:
    state = st.session_state
    index_state = state.get(session.INDEX_STATE)
    store = state.get(session.STORE)
    if index_state is None or store is None:
        st.error("Build an index before chatting.")
        return

    prior_messages = list(state[session.MESSAGES])
    state[session.MESSAGES] = [
        *prior_messages,
        ChatMessage(role="user", content=prompt_text),
    ]

    with st.chat_message("user"):
        st.markdown(prompt_text)

    config = RetrievalConfig(
        mode=state[session.RETRIEVAL_MODE],
        rerank=state[session.RERANK_ENABLED],
    )
    reranker = None
    if config.rerank:
        try:
            reranker = runtime.get_reranker()
        except Exception:  # noqa: BLE001 - retrieval falls back to fused ranking
            logger.exception("Could not load the reranker")

    with st.chat_message("assistant"), st.status(
        "Searching documents…", expanded=False
    ) as status:
        try:
            condense_model = runtime.get_language_model(CONDENSE_EFFORT)
            standalone = condense_question(
                prompt_text,
                prior_messages,
                condense_model,
            )

            status.update(label="Retrieving chunks…")
            retrieval = pipeline.retrieve(
                standalone,
                runtime.get_embedding_backend(embedding_key),
                store,
                index_state,
                config,
                state[session.TOP_K],
                reranker,
            )

            status.update(label="Writing the answer…")
            prompt = pipeline.build_prompt(
                standalone,
                retrieval.hits,
                state[session.SYSTEM_PROMPT],
            )
            model = runtime.get_language_model(state[session.EFFORT])
            history = [
                {"role": _message_role(message), "content": _message_content(message)}
                for message in prior_messages
            ]
            result = pipeline.generate(
                prompt,
                model,
                state[session.EFFORT],
                history=history,
            )

            st.markdown(result.answer)
            ui.render_source_groups(prompt.source_groups)
            st.caption(
                f"Searched for: {standalone} · "
                f"{ui.retrieval_label(retrieval.mode, retrieval.reranked)}"
            )
            for note in retrieval.notes:
                st.caption(note)

            state[session.MESSAGES] = [
                *state[session.MESSAGES],
                ChatMessage(
                    role="assistant",
                    content=result.answer,
                    sources=prompt.source_groups,
                    standalone_question=standalone,
                    retrieval_mode=retrieval.mode,
                    reranked=retrieval.reranked,
                ),
            ]
            status.update(label="Answer ready", state="complete")
        except Exception as exc:  # noqa: BLE001 - keep the user turn for retry
            logger.exception("Chat turn failed")
            status.update(label="Could not answer", state="error")
            st.error(f"Could not answer: {exc}")
            return

    st.rerun()


def render(embedding_key: str) -> None:
    """Render the chat stage."""
    st.subheader("Chat")
    state = st.session_state
    index_state = state.get(session.INDEX_STATE)

    if index_state is None:
        with st.container(border=True):
            st.caption("Build an index in Index & retrieve before chatting.")
            st.button(
                "Go to Index & retrieve",
                icon=":material/arrow_back:",
                on_click=_go_to_index,
            )
        return

    current_signature = session.index_signature(
        state.get(session.SOURCE_FINGERPRINT, ""),
        embedding_key,
        state[session.CHUNK_SIZE],
        state[session.CHUNK_OVERLAP],
    )
    if index_state.signature != current_signature:
        st.warning(
            "The index is stale. Rebuild it in Index & retrieve before chatting."
        )
        st.button(
            "Go to Index & retrieve",
            icon=":material/arrow_back:",
            on_click=_go_to_index,
        )
        return

    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        st.caption(
            f"Top {state[session.TOP_K]} chunks · "
            f"{ui.retrieval_config_label(state[session.RETRIEVAL_MODE], state[session.RERANK_ENABLED])} · "
            f"effort {state[session.EFFORT]}"
        )
    with right:
        if st.button("Clear chat", icon=":material/delete_sweep:", type="tertiary"):
            session.reset_chat()
            st.rerun()

    for message in state[session.MESSAGES]:
        role = _message_role(message)
        with st.chat_message(role):
            st.markdown(_message_content(message))
            sources = _message_sources(message)
            if sources:
                with st.expander("Sources", icon=":material/library_books:"):
                    ui.render_source_groups(sources)
            standalone = _message_value(message, "standalone_question")
            if role == "assistant" and standalone:
                mode = _message_value(
                    message,
                    "retrieval_mode",
                    state[session.RETRIEVAL_MODE],
                )
                reranked = bool(_message_value(message, "reranked", False))
                st.caption(
                    f"Searched for: {standalone} · "
                    f"{ui.retrieval_label(mode, reranked)}"
                )

    if not get_api_key("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY is not configured, so chat cannot run.")
        st.code(
            "OPENAI_API_KEY=sk-...\n"
            '# Streamlit Secrets: OPENAI_API_KEY = "sk-..."',
            language="bash",
        )
        st.caption("Existing messages stay visible; add a key to continue the chat.")
        return

    if not state[session.MESSAGES]:
        suggestion = st.pills(
            "Suggested questions",
            SUGGESTED_QUESTIONS,
            label_visibility="collapsed",
        )
        if suggestion:
            _process_prompt(suggestion, embedding_key)
            return

    prompt = st.chat_input("Ask a question about your documents…")
    if prompt:
        _process_prompt(prompt, embedding_key)
