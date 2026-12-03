"""Stage 3: generate an answer with GPT-6 Luna."""

from __future__ import annotations

import logging

import streamlit as st

from .. import pipeline, runtime, session, ui
from ..config import get_api_key
from ..models import EFFORT_LEVELS, MODEL_LABEL, MissingAPIKeyError

logger = logging.getLogger(__name__)


def _go_to_augment() -> None:
    st.session_state[session.STAGE] = session.STAGES[1]


def _run_generation(prompt, effort: str) -> None:
    try:
        with st.status("Calling GPT-6 Luna…", expanded=True) as status:
            model = runtime.get_language_model(effort)
            result = pipeline.generate(prompt, model, effort)
            st.session_state[session.GENERATION] = result
            status.update(label="Answer ready", state="complete")
        st.rerun()
    except MissingAPIKeyError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - surface the provider message
        logger.exception("Generation failed")
        st.error(f"Generation failed: {exc}")


def _render_result(prompt, result) -> None:
    st.markdown(result.answer)

    with st.expander("Sources", icon=":material/library_books:"):
        ui.render_source_groups(prompt.source_groups)

    columns = st.columns(3)
    columns[0].metric("Prompt tokens", f"{result.prompt_tokens:,}")
    columns[1].metric("Completion tokens", f"{result.completion_tokens:,}")
    columns[2].metric("Total tokens", f"{result.total_tokens:,}")

    with st.expander("Raw call", icon=":material/terminal:"):
        st.caption(f"{result.model_label} · effort {result.effort}")
        st.markdown("**System prompt**")
        st.code(result.system_prompt, language="text")
        st.markdown("**User message**")
        st.code(result.user_message, language="text")
        st.markdown("**Response**")
        st.text(result.answer)

    if st.button(
        "Regenerate",
        icon=":material/refresh:",
        type="tertiary",
    ):
        st.session_state[session.GENERATION] = None
        st.rerun()


def render() -> None:
    """Render the generation stage."""
    st.subheader("Generation")
    prompt = st.session_state.get(session.PROMPT)

    if prompt is None:
        with st.container(border=True):
            st.caption("Build a prompt in Augment before generating an answer.")
            st.button(
                "Go to Augment",
                icon=":material/arrow_back:",
                on_click=_go_to_augment,
            )
        return

    has_key = bool(get_api_key("OPENAI_API_KEY"))

    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge(
                MODEL_LABEL,
                icon=":material/model_training:",
                color="blue",
            )
        effort = st.segmented_control(
            "Reasoning effort",
            EFFORT_LEVELS,
            key=session.EFFORT,
            required=True,
        )
        st.caption("Higher effort is slower and costs more.")

        if not has_key:
            st.error(
                "OPENAI_API_KEY is not configured, so GPT-6 Luna cannot run."
            )
            st.code(
                "OPENAI_API_KEY=sk-...\n"
                '# Streamlit Secrets: OPENAI_API_KEY = "sk-..."',
                language="bash",
            )

        if st.button(
            "Generate answer",
            type="primary",
            icon=":material/auto_awesome:",
            width="stretch",
            disabled=not has_key,
        ):
            _run_generation(prompt, effort or "Low")

    generation = st.session_state.get(session.GENERATION)
    if generation is not None:
        _render_result(prompt, generation)
