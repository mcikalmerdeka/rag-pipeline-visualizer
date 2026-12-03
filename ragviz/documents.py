"""In-memory document loading, metadata enrichment, and chunking."""

from __future__ import annotations

import io
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, SUPPORTED_FILE_TYPES

_MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
    "webp": "image/webp",
}


class DocumentLoadError(ValueError):
    """Raised when an uploaded document cannot be loaded."""


@dataclass
class LoadedDocument:
    """One extractable unit of a source document."""

    text: str
    metadata: dict[str, Any]


@dataclass
class Chunk:
    """A retrievable piece of a loaded document."""

    text: str
    metadata: dict[str, Any]


@dataclass
class LoadResult:
    """Outcome of loading one or more uploaded files."""

    documents: list[LoadedDocument]
    errors: list[str]
    loaded_files: list[str]
    failed_files: list[str]


def get_file_extension(filename: str) -> str:
    """Return a lowercase extension without the leading dot."""
    return os.path.splitext(filename)[1].lower().lstrip(".")


def get_file_type(filename: str) -> str:
    """Map an extension to the configured file type."""
    extension = get_file_extension(filename)
    for file_type, extensions in SUPPORTED_FILE_TYPES.items():
        if extension in extensions:
            return file_type
    return "unknown"


def _file_metadata(uploaded_file, file_type: str) -> dict[str, Any]:
    return {
        "source": uploaded_file.name,
        "filename": uploaded_file.name,
        "file_size_bytes": len(uploaded_file.getvalue()),
        "uploaded_at": datetime.now().isoformat(),
        "file_type": file_type.upper(),
    }


def _load_pdf(uploaded_file) -> list[LoadedDocument]:
    data = uploaded_file.getvalue()
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentLoadError(
            f"Failed to load PDF '{uploaded_file.name}': {exc}"
        ) from exc

    try:
        page_count = document.page_count
        documents: list[LoadedDocument] = []
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            metadata = {
                **_file_metadata(uploaded_file, "pdf"),
                "page_number": page_number,
                "page_count": page_count,
            }
            documents.append(LoadedDocument(text=text, metadata=metadata))
    finally:
        document.close()

    if not documents:
        raise DocumentLoadError(
            f"No extractable text found in PDF: {uploaded_file.name}"
        )
    return documents


def _load_docx(uploaded_file) -> list[LoadedDocument]:
    from docx import Document as DocxDocument

    try:
        word_document = DocxDocument(io.BytesIO(uploaded_file.getvalue()))
    except Exception as exc:
        raise DocumentLoadError(
            f"Failed to load Word document '{uploaded_file.name}': {exc}"
        ) from exc

    parts: list[str] = []
    for paragraph in word_document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())
    for table in word_document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    if not parts:
        raise DocumentLoadError(
            f"No text content found in Word document: {uploaded_file.name}"
        )

    section_count = len(parts)
    return [
        LoadedDocument(
            text=part,
            metadata={
                **_file_metadata(uploaded_file, "word"),
                "section_number": index,
                "section_count": section_count,
            },
        )
        for index, part in enumerate(parts, start=1)
    ]


def _load_txt(uploaded_file) -> list[LoadedDocument]:
    text = uploaded_file.getvalue().decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise DocumentLoadError(f"No text found in file: {uploaded_file.name}")
    return [
        LoadedDocument(
            text=text,
            metadata=_file_metadata(uploaded_file, "text"),
        )
    ]


def _load_image(uploaded_file) -> list[LoadedDocument]:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(uploaded_file.getvalue())) as image:
            width, height = image.size
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read image '{uploaded_file.name}': {exc}"
        ) from exc

    extension = get_file_extension(uploaded_file.name) or "png"
    metadata = {
        **_file_metadata(uploaded_file, "image"),
        "image_width": width,
        "image_height": height,
        "mime_type": _MIME_TYPES.get(extension, "image/jpeg"),
    }
    return [
        LoadedDocument(
            text=f"[IMAGE: {uploaded_file.name} - {width}x{height} pixels]",
            metadata=metadata,
        )
    ]


def load_uploaded_file(uploaded_file) -> list[LoadedDocument]:
    """Dispatch one uploaded file to the correct loader."""
    file_type = get_file_type(uploaded_file.name)

    if file_type == "pdf":
        return _load_pdf(uploaded_file)
    if file_type == "word":
        return _load_docx(uploaded_file)
    if file_type == "text":
        return _load_txt(uploaded_file)
    if file_type == "image":
        return _load_image(uploaded_file)

    extension = get_file_extension(uploaded_file.name)
    if extension == "doc":
        raise DocumentLoadError(
            f"Legacy .doc files are not supported: '{uploaded_file.name}'. "
            "Save the document as .docx and upload it again."
        )
    raise DocumentLoadError(
        f"Unsupported file type '.{extension}' for '{uploaded_file.name}'. "
        "Supported formats: PDF, DOCX, TXT, and images "
        "(PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP)."
    )


def load_uploaded_files(files) -> LoadResult:
    """Load many uploaded files, collecting per-file failures."""
    if not files:
        raise DocumentLoadError("No files provided to load.")

    documents: list[LoadedDocument] = []
    errors: list[str] = []
    loaded_files: list[str] = []
    failed_files: list[str] = []

    for uploaded_file in files:
        try:
            documents.extend(load_uploaded_file(uploaded_file))
            loaded_files.append(uploaded_file.name)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
            errors.append(f"{uploaded_file.name}: {exc}")
            failed_files.append(uploaded_file.name)

    if not documents:
        raise DocumentLoadError("Failed to load all documents:\n" + "\n".join(errors))

    return LoadResult(
        documents=documents,
        errors=errors,
        loaded_files=loaded_files,
        failed_files=failed_files,
    )


def load_text(text: str, filename: str = "manual_input.txt") -> list[LoadedDocument]:
    """Wrap pasted text as a loadable document."""
    if not text.strip():
        raise DocumentLoadError("No text to index. Add text or upload a document.")

    return [
        LoadedDocument(
            text=text,
            metadata={
                "source": filename,
                "filename": filename,
                "file_size_bytes": len(text.encode("utf-8")),
                "uploaded_at": datetime.now().isoformat(),
                "file_type": "TEXT",
            },
        )
    ]


def chunk_documents(
    documents: Sequence[LoadedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split loaded documents into overlapping chunks with global indices."""
    if not documents:
        raise ValueError("No documents to chunk.")
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than the chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    pending: list[Chunk] = []
    for document in documents:
        for piece in splitter.split_text(document.text):
            text = piece.strip()
            if text:
                pending.append(Chunk(text=text, metadata=dict(document.metadata)))

    if not pending:
        raise ValueError("Chunking produced no results. The document may be empty.")

    total_chunks = len(pending)
    for index, chunk in enumerate(pending):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["total_chunks"] = total_chunks

    return pending


def format_context(chunks: Sequence[Chunk]) -> str:
    """Format chunks with source headers for the prompt."""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.metadata
        parts: list[str] = []
        if metadata.get("filename"):
            parts.append(f"File: {metadata['filename']}")
        if metadata.get("page_number"):
            parts.append(f"Page: {metadata['page_number']}")
        if metadata.get("section_number"):
            parts.append(f"Section: {metadata['section_number']}")
        if metadata.get("chunk_index") is not None:
            parts.append(
                f"Chunk: {metadata['chunk_index'] + 1}/"
                f"{metadata.get('total_chunks', '?')}"
            )

        header = f"--- Source {index} ---"
        if parts:
            header += f"\n[{' | '.join(parts)}]"
        blocks.append(f"{header}\n\n{chunk.text}")

    return "\n\n".join(blocks)
