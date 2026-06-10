"""Memory — Astra remembers you across sessions.

Phase 3 ships a lean local implementation: SQLite + embeddings (Ollama
nomic-embed-text, hashing fallback) + fast-tier LLM fact extraction.
Mem0 + Qdrant remain a drop-in upgrade behind the `MemoryStore` protocol
if scale ever justifies them — see IMPLEMENTATION_PLAN §2.5.
"""

from astra.memory.build import build_memory
from astra.memory.store import SQLiteMemoryStore
from astra.memory.types import Embedder, MemoryItem, MemoryStore

__all__ = ["Embedder", "MemoryItem", "MemoryStore", "SQLiteMemoryStore", "build_memory"]
