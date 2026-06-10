"""Construct the memory store from settings.

Embedder selection mirrors the voice-adapter philosophy: try the good
thing (Ollama's nomic-embed-text), fall back to the dependency-free thing
(feature hashing), log which one is live. The store itself is always
SQLite — it has no failure mode worth a fallback.
"""

from __future__ import annotations

import httpx

from astra.config import get_settings
from astra.memory.embedder import HashEmbedder, OllamaEmbedder
from astra.memory.store import SQLiteMemoryStore
from astra.memory.types import Embedder, MemoryStore
from astra.observability.logging import get_logger

_log = get_logger(__name__)


def _ollama_has_model(base_url: str, model: str) -> bool:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
        response.raise_for_status()
    except httpx.HTTPError:
        return False
    names = [m.get("name", "") for m in response.json().get("models", [])]
    return any(n == model or n.startswith(f"{model}:") for n in names)


def build_memory() -> MemoryStore | None:
    settings = get_settings()
    if not settings.memory_enabled:
        _log.info("memory.disabled")
        return None

    embedder: Embedder
    if _ollama_has_model(settings.ollama_base_url, settings.memory_embed_model):
        embedder = OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model=settings.memory_embed_model,
        )
        # Semantic embedders score *everything* somewhat similar (unrelated
        # pairs land ~0.3-0.45 on nomic) — a floor of 0.25 recalls junk into
        # every prompt and the model then recites it ("we both know I don't
        # drink coffee"). 0.55 keeps recall to genuinely related memories.
        min_score = 0.55
        _log.info("memory.embedder", impl="ollama", model=settings.memory_embed_model)
    else:
        embedder = HashEmbedder()
        min_score = 0.25  # lexical scores run lower; floor calibrated in tests
        _log.info(
            "memory.embedder",
            impl="hash",
            note=f"pull '{settings.memory_embed_model}' in Ollama for semantic recall",
        )

    db_path = settings.data_dir / "memory.sqlite"
    return SQLiteMemoryStore(db_path, embedder, min_recall_score=min_score)
