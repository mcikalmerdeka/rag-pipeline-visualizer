"""Stage 1 helper behavior that is easier to pin outside AppTest."""

from __future__ import annotations

from types import SimpleNamespace

import ragviz.views.index as index_view


def test_manual_source_does_not_inherit_uploaded_filename(monkeypatch):
    state = {
        "source_name": "report.pdf",
        "source_manual_name": "manual_input.txt",
        "file_cache": {},
    }
    monkeypatch.setattr(index_view, "st", SimpleNamespace(session_state=state))

    documents, source_name, _ = index_view._resolve_source(None, "manual text")

    assert documents[0].metadata["filename"] == "manual_input.txt"
    assert source_name == "manual_input.txt"
