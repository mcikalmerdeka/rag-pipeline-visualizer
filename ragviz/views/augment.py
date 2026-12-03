"""Stage 2: inspect the augmented prompt."""

from __future__ import annotations

import streamlit as st

from .. import pipeline, session, ui
from ..prompts import DEFAULT_SYSTEM_PROMPT


def _reset_system_prompt() -> None:
    st.session_state[session.SYSTEM_PROMPT] = DEFAULT_SYSTEM_PROMPT


def _go_to_index() -> None:
    st.session_state[session.STAGE] = session.STAGES[0]


def _go_to_generation() -> None:
    st.session_state[session.STAGE] = session.STAGES[2]


def render() -> None:
    """Render the prompt construction stage."""
    st.subheader("Augmentation")
    retrieval = st.session_state.get(session.RETRIEVAL)

    if retrieval is None:
        with st.container(border=True):
            st.caption(
                "Run a query in Index & retrieve first to inspect the prompt."
            )
            st.button(
                "Go to Index & retrieve",
                icon=":material/arrow_back:",
                on_click=_go_to_index,
            )
        return

    st.caption(
        "Prompt construction · "
        + ui.retrieval_config_label(
            st.session_state[session.RETRIEVAL_MODE],
            st.session_state[session.RERANK_ENABLED],
        )
    )

    with st.container(border=True):
        st.subheader("System prompt")
        system_prompt = st.text_area(
            "Instructions sent before the retrieved context",
            key=session.SYSTEM_PROMPT,
            height=160,
        )
        st.button(
            "Reset to default",
            icon=":material/restart_alt:",
            type="tertiary",
            on_click=_reset_system_prompt,
        )

    prompt = pipeline.build_prompt(retrieval.query, retrieval.hits, system_prompt)
    st.session_state[session.PROMPT] = prompt

    with st.container(border=True):
        st.subheader("Retrieved context")
        ui.render_source_groups(prompt.source_groups)

    with st.container(border=True):
        st.subheader("Assembled prompt")
        st.caption(f"~{prompt.token_estimate:,} tokens (approximate)")
        with st.expander("View full user message", icon=":material/code:"):
            st.code(prompt.user_message, language="text")

        st.button(
            "Continue to generation",
            type="primary",
            icon=":material/arrow_forward:",
            width="stretch",
            on_click=_go_to_generation,
        )
