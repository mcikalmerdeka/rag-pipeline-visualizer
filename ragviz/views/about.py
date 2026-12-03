"""About panel: RAG basics, model card, and limitations."""

from __future__ import annotations

import streamlit as st

from ..config import ASSETS_DIR


def render() -> None:
    """Render the sidebar About content."""
    st.markdown("**What is RAG?**")
    st.markdown(
        "Retrieval-Augmented Generation grounds a language model in your "
        "documents. The app separates the pipeline into four inspectable modes."
    )

    diagram = ASSETS_DIR / "Clearest RAG Diagram.jpg"
    if diagram.exists():
        st.image(str(diagram), caption="RAG pipeline architecture", width="stretch")
    else:
        st.image(
            "https://raw.githubusercontent.com/mcikalmerdeka/"
            "rag-pipeline-visualizer/main/assets/Clearest%20RAG%20Diagram.jpg",
            caption="RAG pipeline architecture (remote fallback)",
            width="stretch",
        )

    st.markdown("**Four modes**")
    st.markdown(
        "1. **Index & retrieve** — chunk, embed, store, search, and visualize.\n"
        "2. **Augment** — inspect the prompt built from retrieved chunks.\n"
        "3. **Generate** — call GPT-6 Luna and inspect usage.\n"
        "4. **Chat** — ask follow-ups with citations and the same retrieval."
    )

    st.markdown("**Model card**")
    st.markdown(
        "- **GPT-6 Luna** · `gpt-6-luna` (OpenAI)\n"
        "- **Reasoning effort** · None / Low / Medium / High; default Low\n"
        "- **Embeddings** · local `all-MiniLM-L6-v2` or OpenAI `text-embedding-3-large`\n"
        "- **Retrieval** · dense Chroma + BM25, fused with RRF\n"
        "- **Reranker** · FlashRank `ms-marco-TinyBERT-L-2-v2` (ONNX)"
    )

    st.markdown("**Limitations**")
    st.markdown(
        "- The index lasts for the current browser session only.\n"
        "- There is no external web search or vision analysis.\n"
        "- Responses are not streamed; answers appear when complete.\n"
        "- Answers can be wrong; the sources show the evidence.\n"
        "- Legacy `.doc` files are not supported; save them as `.docx`."
    )

    st.markdown("**Author**")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka**\n\n"
        "[Email](mailto:mcikalmerdeka@gmail.com) · "
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )
