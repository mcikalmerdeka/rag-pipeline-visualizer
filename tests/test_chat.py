"""Chat history conversion and follow-up condensation."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from ragviz.chat import ChatMessage, condense_question, history_messages


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeModel:
    def __init__(self, response=None, error=None):
        self._response = response or FakeResponse("standalone question")
        self._error = error
        self.messages = []

    def invoke(self, messages):
        self.messages = messages
        if self._error:
            raise self._error
        return self._response


def test_no_history_returns_question_unchanged():
    model = FakeModel()

    result = condense_question("What about that?", [], model)

    assert result == "What about that?"
    assert model.messages == []


def test_with_history_rewrites_question():
    model = FakeModel(FakeResponse("What is retrieval?"))
    history = [
        ChatMessage(role="user", content="Explain RAG"),
        ChatMessage(role="assistant", content="RAG combines retrieval and generation."),
    ]

    result = condense_question("What about retrieval?", history, model)

    assert result == "What is retrieval?"
    assert isinstance(model.messages[0], HumanMessage)
    assert model.messages[0].content == "Explain RAG"
    assert isinstance(model.messages[1], AIMessage)
    assert "Standalone question:" in model.messages[-1].content


def test_condense_failure_returns_original_question():
    model = FakeModel(error=RuntimeError("provider down"))
    history = [ChatMessage(role="user", content="Explain RAG")]

    result = condense_question("What about retrieval?", history, model)

    assert result == "What about retrieval?"


def test_history_conversion_keeps_last_six_messages():
    history = [
        ChatMessage(role="user" if index % 2 == 0 else "assistant", content=f"m{index}")
        for index in range(8)
    ]

    messages = history_messages(history, limit=6)

    assert len(messages) == 6
    assert all(message.content == f"m{index}" for index, message in enumerate(messages, start=2))
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)


def test_assistant_chat_message_carries_sources_and_query():
    message = ChatMessage(
        role="assistant",
        content="Answer",
        sources=[{"filename": "a.txt"}],
        standalone_question="standalone",
        retrieval_mode="Hybrid",
        reranked=True,
    )

    assert message.sources == [{"filename": "a.txt"}]
    assert message.standalone_question == "standalone"
    assert message.retrieval_mode == "Hybrid"
    assert message.reranked is True
