"""Pipeline orchestration: indexing, retrieval, prompting, and generation."""

from __future__ import annotations

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ragviz.documents import Chunk, load_text
from ragviz.pipeline import (
    build_index,
    build_prompt,
    build_signature,
    estimate_tokens,
    generate,
    group_sources,
    retrieve,
)
from ragviz.retrieval import BM25Index, RetrievalConfig
from ragviz.store import RetrievalHit


class FakeEmbedding:
    def embed(self, texts):
        return np.array(
            [[float(len(text) % 7), 1.0, 0.0] for text in texts],
            dtype=np.float32,
        )


class FakeStore:
    def __init__(self, hits):
        self._hits = hits

    def query(self, query_embedding, k):
        return self._hits[:k]


class FakeResponse:
    def __init__(self, content, usage_metadata=None, response_metadata=None):
        self.content = content
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata or {}


class FakeModel:
    def __init__(self, response):
        self._response = response
        self.messages = []

    def invoke(self, messages):
        self.messages = messages
        return self._response


def make_hit(index, text, filename="a.txt", page=None, section=None):
    metadata = {
        "filename": filename,
        "file_type": "PDF",
        "chunk_index": index,
        "total_chunks": 2,
    }
    if page is not None:
        metadata["page_number"] = page
    if section is not None:
        metadata["section_number"] = section
    return RetrievalHit(
        chunk_index=index,
        text=text,
        metadata=metadata,
        similarity=0.9,
        dense_rank=index + 1,
        fused_score=0.9,
    )


def test_signature_changes_with_every_input():
    base = build_signature("source", "local:all-MiniLM-L6-v2", 1000, 200)

    assert base == build_signature("source", "local:all-MiniLM-L6-v2", 1000, 200)
    assert base != build_signature("other", "local:all-MiniLM-L6-v2", 1000, 200)
    assert base != build_signature("source", "openai:text-embedding-3-large", 1000, 200)
    assert base != build_signature("source", "local:all-MiniLM-L6-v2", 500, 200)
    assert base != build_signature("source", "local:all-MiniLM-L6-v2", 1000, 50)


def test_build_index_embeds_chunks_and_builds_bm25():
    documents = load_text("alpha beta gamma " * 50, "manual_input.txt")

    state = build_index(
        documents,
        FakeEmbedding(),
        chunk_size=100,
        chunk_overlap=20,
        embedding_key="local:all-MiniLM-L6-v2",
        source_name="manual_input.txt",
        signature="sig",
    )

    assert len(state.chunks) > 0
    assert state.embeddings.shape == (len(state.chunks), 3)
    assert isinstance(state.bm25, BM25Index)
    assert state.signature == "sig"


def test_group_sources_merges_pages():
    hits = [
        make_hit(0, "one", page=2),
        make_hit(1, "two", page=4),
    ]

    groups = group_sources(hits)

    assert len(groups) == 1
    assert groups[0].filename == "a.txt"
    assert len(groups[0].chunks) == 2
    assert groups[0].page_range == "Pages 2-4"


def test_build_prompt_labels_sources_and_question():
    hits = [make_hit(0, "alpha evidence")]

    prompt = build_prompt("What is alpha?", hits, "system prompt")

    assert prompt.system_prompt == "system prompt"
    assert "File: a.txt" in prompt.context_text
    assert "alpha evidence" in prompt.user_message
    assert "What is alpha?" in prompt.user_message
    assert prompt.source_groups[0].filename == "a.txt"
    assert prompt.token_estimate > 0


def test_retrieve_returns_ranked_result_and_query_embedding():
    chunks = [Chunk("alpha text", {"filename": "a.txt", "chunk_index": 0})]
    state = type(
        "State",
        (),
        {
            "chunks": chunks,
            "embeddings": np.zeros((1, 3), dtype=np.float32),
            "bm25": BM25Index(chunks),
        },
    )()
    store = FakeStore([make_hit(0, "alpha text")])

    result = retrieve(
        "alpha",
        FakeEmbedding(),
        store,
        state,
        RetrievalConfig(mode="Dense", rerank=False),
        k=1,
    )

    assert result.query == "alpha"
    assert result.mode == "Dense"
    assert result.reranked is False
    assert len(result.hits) == 1
    assert result.query_embedding.shape == (3,)


def test_retrieve_marks_reranked_when_k_is_one():
    chunks = [
        Chunk("alpha text", {"filename": "a.txt", "chunk_index": 0}),
        Chunk("beta text", {"filename": "b.txt", "chunk_index": 1}),
    ]
    state = type(
        "State",
        (),
        {
            "chunks": chunks,
            "embeddings": np.zeros((2, 3), dtype=np.float32),
            "bm25": BM25Index(chunks),
        },
    )()
    store = FakeStore([make_hit(0, "alpha text"), make_hit(1, "beta text")])

    class Reranker:
        def rerank(self, query, hits, top_k):
            for hit in hits:
                hit.rerank_score = 1.0
            return list(reversed(hits))[:top_k]

    result = retrieve(
        "alpha",
        FakeEmbedding(),
        store,
        state,
        RetrievalConfig(mode="Dense", rerank=True),
        k=1,
        reranker=Reranker(),
    )

    assert result.reranked is True
    assert result.hits[0].rerank_score is not None


def test_generate_extracts_text_and_usage_metadata():
    prompt = build_prompt("question", [make_hit(0, "context")], "system")
    response = FakeResponse(
        [{"type": "text", "text": "The answer"}],
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    )
    model = FakeModel(response)

    result = generate(prompt, model, "Low")

    assert result.answer == "The answer"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (
        10,
        5,
        15,
    )
    assert result.model_label == "GPT-6 Luna"
    assert result.effort == "Low"


def test_generate_reads_response_metadata_token_usage():
    prompt = build_prompt("question", [make_hit(0, "context")], "system")
    response = FakeResponse(
        "Plain answer",
        response_metadata={
            "token_usage": {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "total_tokens": 10,
            }
        },
    )

    result = generate(prompt, FakeModel(response), "High")

    assert result.answer == "Plain answer"
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (
        7,
        3,
        10,
    )


def test_generate_without_usage_returns_zeros():
    prompt = build_prompt("question", [make_hit(0, "context")], "system")
    response = FakeResponse("Answer")

    result = generate(prompt, FakeModel(response), "None")

    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (
        0,
        0,
        0,
    )


def test_generate_inserts_history_between_system_and_user():
    prompt = build_prompt("follow-up", [make_hit(0, "context")], "system")
    model = FakeModel(FakeResponse("Answer"))
    history = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
    ]

    generate(prompt, model, "Low", history=history)

    assert isinstance(model.messages[0], SystemMessage)
    assert isinstance(model.messages[1], HumanMessage)
    assert model.messages[1].content == "first question"
    assert isinstance(model.messages[2], AIMessage)
    assert model.messages[2].content == "first answer"
    assert isinstance(model.messages[3], HumanMessage)
    assert model.messages[3].content == prompt.user_message


def test_estimate_tokens_uses_character_heuristic():
    assert estimate_tokens("abcd" * 10) == 10
    assert estimate_tokens("") == 0
