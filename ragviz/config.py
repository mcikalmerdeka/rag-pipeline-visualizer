"""Application paths, constants, sample texts, and secret lookup."""

from __future__ import annotations

import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOG_DIR = PROJECT_ROOT / "logs"
RERANK_CACHE_DIR = DATA_DIR / "rerank_cache"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RETRIEVAL_K = 3
DEFAULT_RETRIEVAL_MODE = "Hybrid"
DEFAULT_RERANK = True
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 20
RRF_K = 60
RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
DEFAULT_REDUCTION_METHOD = "PCA"
MAX_CHAT_HISTORY = 6
CONDENSE_EFFORT = "None"

SUPPORTED_FILE_TYPES = {
    "pdf": ["pdf"],
    "word": ["docx"],
    "text": ["txt"],
    "image": ["png", "jpg", "jpeg", "gif", "bmp", "tiff", "webp"],
}

ALL_SUPPORTED_EXTENSIONS = tuple(
    extension
    for extensions in SUPPORTED_FILE_TYPES.values()
    for extension in extensions
)

SAMPLE_FILES = {
    "AI & Machine Learning": "AI_Machine_Learning.txt",
    "Climate & Environment": "Climate_Environment.txt",
    "Space Exploration": "Space_Exploration.txt",
    "Elon Musk Biography": "Elon_Musk_Overview.txt",
    "LangGraph Framework": "LangGraph_Overview.txt",
}

logger = logging.getLogger(__name__)


def load_sample_texts() -> dict[str, str]:
    """Load sample documents that still exist in the data directory."""
    samples: dict[str, str] = {}
    for label, filename in SAMPLE_FILES.items():
        path = DATA_DIR / filename
        try:
            samples[label] = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            logger.warning("Sample text is missing: %s", path)
        except OSError as exc:
            logger.warning("Could not read sample text %s: %s", path, exc)
    return samples


def get_secret(name: str) -> str | None:
    """Read a secret from the environment, then Streamlit secrets.

    Environment variables win so local ``.env`` files keep working. The
    Streamlit fallback supports Community Cloud deployments without logging
    the value.
    """
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return None
        try:
            secret = secrets[name]
        except Exception:  # noqa: BLE001 - Streamlit raises several secret errors
            return None
        return str(secret) if secret else None
    except Exception:  # noqa: BLE001 - Streamlit is unavailable outside the app
        return None


def get_api_key(env_name: str) -> str | None:
    """Return a provider API key without caching it at import time."""
    return get_secret(env_name)
