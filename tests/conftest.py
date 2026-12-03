"""Shared test doubles and document factories."""

from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document as DocxDocument
from PIL import Image


class FakeUploadedFile:
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data

    def getbuffer(self):
        return memoryview(self._data)

    @property
    def size(self) -> int:
        return len(self._data)


def make_pdf_bytes(text: str = "Hello RAG") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def make_docx_bytes(
    paragraphs: list[str],
    table_rows: list[list[str]] | None = None,
) -> bytes:
    document = DocxDocument()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for row_index, row in enumerate(table_rows):
            for column_index, value in enumerate(row):
                table.cell(row_index, column_index).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_png_bytes(width: int = 32, height: int = 24) -> bytes:
    image = Image.new("RGB", (width, height), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def fake_uploaded_file():
    return FakeUploadedFile


@pytest.fixture
def pdf_bytes():
    return make_pdf_bytes


@pytest.fixture
def docx_bytes():
    return make_docx_bytes


@pytest.fixture
def png_bytes():
    return make_png_bytes
