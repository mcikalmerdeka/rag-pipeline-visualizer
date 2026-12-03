"""Prompt text and suggested questions for the RAG visualizer."""

from __future__ import annotations

DEFAULT_SYSTEM_PROMPT = """You are a careful RAG research assistant.
Answer from the supplied document context. Cite the file and page or section
when you can. Never invent details that are not in the context."""

DOCUMENT_ONLY_INSTRUCTIONS = """Answer the question using only the document context below.
If the context does not contain enough information, say clearly that the
documents do not answer the question. Be concise and factual."""

CONDENSE_INSTRUCTIONS = """Rewrite the follow-up question as a standalone search query.
Use the conversation for context, but do not answer the question. Return only
the rewritten question, with no preamble or explanation."""

SUGGESTED_QUESTIONS = [
    "Summarize this document.",
    "What are the key findings?",
    "List the main topics.",
    "What questions does this document answer?",
]
