"""Document loading, chunking, and context formatting."""

from __future__ import annotations

import pytest

from ragviz.documents import (
    DocumentLoadError,
    chunk_documents,
    format_context,
    get_file_type,
    load_text,
    load_uploaded_file,
    load_uploaded_files,
)


def test_load_text_handles_utf8_bom(fake_uploaded_file):
    uploaded = fake_uploaded_file("notes.txt", "\ufeffHello RAG".encode("utf-8"))

    documents = load_uploaded_file(uploaded)

    assert documents[0].text == "Hello RAG"
    assert documents[0].metadata["file_type"] == "TEXT"
    assert documents[0].metadata["filename"] == "notes.txt"


def test_pdf_pages_keep_page_metadata(fake_uploaded_file, pdf_bytes):
    uploaded = fake_uploaded_file("report.pdf", pdf_bytes("Page one content"))

    documents = load_uploaded_file(uploaded)

    assert len(documents) == 1
    assert "Page one content" in documents[0].text
    assert documents[0].metadata["page_number"] == 1
    assert documents[0].metadata["page_count"] == 1


def test_docx_sections_keep_metadata(fake_uploaded_file, docx_bytes):
    uploaded = fake_uploaded_file(
        "memo.docx",
        docx_bytes(["First paragraph", "Second paragraph"], [["Alpha", "Beta"]]),
    )

    documents = load_uploaded_file(uploaded)

    assert len(documents) == 3
    assert [document.metadata["section_number"] for document in documents] == [1, 2, 3]
    assert all(document.metadata["section_count"] == 3 for document in documents)
    assert any("Alpha | Beta" in document.text for document in documents)


def test_image_placeholder_includes_dimensions(fake_uploaded_file, png_bytes):
    uploaded = fake_uploaded_file("diagram.png", png_bytes(32, 24))

    documents = load_uploaded_file(uploaded)

    assert documents[0].text.startswith("[IMAGE: diagram.png")
    assert "32x24" in documents[0].text
    assert documents[0].metadata["image_width"] == 32
    assert documents[0].metadata["image_height"] == 24


def test_legacy_doc_is_rejected(fake_uploaded_file):
    uploaded = fake_uploaded_file("legacy.doc", b"binary")

    with pytest.raises(DocumentLoadError, match="docx"):
        load_uploaded_file(uploaded)


def test_empty_text_is_rejected(fake_uploaded_file):
    uploaded = fake_uploaded_file("empty.txt", b"   ")

    with pytest.raises(DocumentLoadError, match="No text"):
        load_uploaded_file(uploaded)


def test_load_uploaded_files_collects_errors(fake_uploaded_file):
    good = fake_uploaded_file("good.txt", b"hello world")
    bad = fake_uploaded_file("bad.doc", b"binary")

    result = load_uploaded_files([good, bad])

    assert result.loaded_files == ["good.txt"]
    assert result.failed_files == ["bad.doc"]
    assert result.errors
    assert len(result.documents) == 1


def test_chunking_preserves_metadata_and_global_indices():
    documents = load_text("alpha beta gamma " * 60, "manual_input.txt")

    chunks = chunk_documents(documents, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[-1].metadata["chunk_index"] == len(chunks) - 1
    assert all(chunk.metadata["total_chunks"] == len(chunks) for chunk in chunks)
    assert all(chunk.metadata["filename"] == "manual_input.txt" for chunk in chunks)


def test_format_context_labels_sources():
    chunks = chunk_documents(load_text("RAG context text", "manual_input.txt"))

    context = format_context(chunks)

    assert "--- Source 1 ---" in context
    assert "File: manual_input.txt" in context
    assert "Chunk: 1/" in context
    assert "RAG context text" in context


def test_file_type_mapping():
    assert get_file_type("report.pdf") == "pdf"
    assert get_file_type("memo.docx") == "word"
    assert get_file_type("notes.txt") == "text"
    assert get_file_type("photo.png") == "image"
    assert get_file_type("legacy.doc") == "unknown"
