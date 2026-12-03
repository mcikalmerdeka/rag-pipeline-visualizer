"""Chat history conversion and follow-up condensation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from .config import MAX_CHAT_HISTORY
from .prompts import CONDENSE_INSTRUCTIONS

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    """One turn in the chat transcript."""

    role: str
    content: str
    sources: list[Any] = field(default_factory=list)
    standalone_question: str | None = None
    retrieval_mode: str | None = None
    reranked: bool | None = None


def _field(message: ChatMessage | dict, name: str, default=None):
    if isinstance(message, dict):
        return message.get(name, default)
    return getattr(message, name, default)


def history_messages(
    history: list[ChatMessage] | list[dict],
    limit: int = MAX_CHAT_HISTORY,
) -> list:
    """Convert the last turns into LangChain messages."""
    messages: list = []
    for message in history[-limit:]:
        content = str(_field(message, "content", ""))
        if not content:
            continue
        role = _field(message, "role")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _response_text(response) -> str:
    text = getattr(response, "text", None)
    if text:
        return str(text)

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def condense_question(
    question: str,
    history: list[ChatMessage] | list[dict],
    model,
) -> str:
    """Rewrite a follow-up into a standalone retrieval query."""
    if not history:
        return question

    messages = [
        *history_messages(history),
        HumanMessage(
            content=(
                f"{CONDENSE_INSTRUCTIONS}\n\n"
                f"Follow-up question: {question}\n\n"
                "Standalone question:"
            )
        ),
    ]

    try:
        response = model.invoke(messages)
        rewritten = _response_text(response).strip()
        return rewritten or question
    except Exception:  # noqa: BLE001 - fall back to the original question
        logger.exception("Could not condense the follow-up question")
        return question
