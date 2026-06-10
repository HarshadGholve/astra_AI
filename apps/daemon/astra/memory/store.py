"""SQLite-backed memory store.

One file under the daemon's data dir holds everything: memories with their
embeddings (JSON-encoded — at personal scale the simplicity beats BLOB
packing) and a small key/value user profile.

Recall is brute-force cosine over all stored embeddings, in process. That
is the right call until the store holds tens of thousands of memories,
which for a personal assistant is years away. The `MemoryStore` protocol
is the seam — Mem0 + Qdrant can replace this class without touching the
agent (IMPLEMENTATION_PLAN §2.5 decision note).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from astra.memory.embedder import cosine
from astra.memory.types import Embedder, MemoryItem
from astra.observability.logging import get_logger

_log = get_logger(__name__)

# Near-duplicates above this similarity are not stored twice.
_DEDUP_THRESHOLD = 0.93

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'fact',
    created_at TEXT NOT NULL,
    embedding TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profile (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class SQLiteMemoryStore:
    """Implements the `MemoryStore` protocol over a local SQLite file."""

    def __init__(
        self,
        db_path: Path | str,
        embedder: Embedder,
        *,
        min_recall_score: float = 0.25,
    ) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self._min_recall_score = min_recall_score
        self._db = sqlite3.connect(str(self._path), check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._db.commit()
        # Serialise writes across concurrent agent turns / background tasks.
        self._lock = asyncio.Lock()
        _log.info("memory.opened", path=str(self._path), embedder=type(embedder).__name__)

    # ------------------------------------------------------------------ write

    async def remember(self, text: str, *, kind: str = "fact") -> int:
        text = text.strip()
        if not text:
            return -1

        embedding = await self._embedder.embed(text)

        async with self._lock:
            # Dedup: skip if something near-identical is already stored.
            for _mid, _text, _kind, _created, stored in self._rows():
                if cosine(embedding, stored) >= _DEDUP_THRESHOLD:
                    _log.info("memory.dedup_skip", text=text[:60])
                    return _mid

            now = datetime.now(tz=UTC).isoformat()
            cursor = self._db.execute(
                "INSERT INTO memories (text, kind, created_at, embedding) VALUES (?, ?, ?, ?)",
                (text, kind, now, json.dumps(embedding)),
            )
            self._db.commit()
            memory_id = int(cursor.lastrowid or -1)
            _log.info("memory.stored", id=memory_id, kind=kind, text=text[:60])
            return memory_id

    async def forget(self, memory_id: int) -> bool:
        async with self._lock:
            cursor = self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._db.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------ read

    async def recall(self, query: str, *, limit: int = 5) -> list[MemoryItem]:
        query_embedding = await self._embedder.embed(query)
        scored = [
            MemoryItem(
                id=mid,
                text=text,
                kind=kind,
                created_at=created,
                score=cosine(query_embedding, embedding),
            )
            for mid, text, kind, created, embedding in self._rows()
        ]
        scored.sort(key=lambda m: m.score, reverse=True)
        # Low-similarity hits are noise — don't inject irrelevant memories
        # into the prompt just because slots are free.
        return [m for m in scored[:limit] if m.score >= self._min_recall_score]

    async def all_memories(self, *, limit: int = 200) -> list[MemoryItem]:
        rows = self._db.execute(
            "SELECT id, text, kind, created_at FROM memories ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [MemoryItem(id=r[0], text=r[1], kind=r[2], created_at=r[3]) for r in rows]

    # ----------------------------------------------------------------- profile

    async def get_profile(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM profile WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    async def set_profile(self, key: str, value: str) -> None:
        async with self._lock:
            now = datetime.now(tz=UTC).isoformat()
            self._db.execute(
                "INSERT INTO profile (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, value, now),
            )
            self._db.commit()
            _log.info("memory.profile_set", key=key)

    async def close(self) -> None:
        self._db.close()

    # ----------------------------------------------------------------- internal

    def _rows(self) -> list[tuple[int, str, str, str, list[float]]]:
        rows = self._db.execute(
            "SELECT id, text, kind, created_at, embedding FROM memories"
        ).fetchall()
        return [(r[0], r[1], r[2], r[3], json.loads(r[4])) for r in rows]
