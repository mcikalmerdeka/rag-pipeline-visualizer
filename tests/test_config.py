"""Configuration and sample loading behavior."""

from __future__ import annotations

from pathlib import Path

import ragviz.config as config


def test_load_sample_texts_returns_existing_files(monkeypatch, tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "present.txt").write_text("hello world", encoding="utf-8")

    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(
        config,
        "SAMPLE_FILES",
        {"Present": "present.txt", "Missing": "missing.txt"},
    )

    samples = config.load_sample_texts()

    assert samples == {"Present": "hello world"}


def test_get_secret_prefers_environment(monkeypatch):
    monkeypatch.setenv("RAGVIZ_TEST_SECRET", "from-env")

    assert config.get_secret("RAGVIZ_TEST_SECRET") == "from-env"


def test_get_secret_returns_none_when_missing(monkeypatch):
    monkeypatch.delenv("RAGVIZ_TEST_SECRET", raising=False)

    assert config.get_secret("RAGVIZ_TEST_SECRET") is None
