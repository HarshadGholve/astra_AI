"""Memory layer types and protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class MemoryItem:
    id: int
    text: str
    kind: str  # fact | preference | event
    created_at: str  # ISO 8601
    score: float = 0.0  # similarity to the recall query, 0..1


@runtime_checkable
class Embedder(Protocol):
    """Text → vector. Implementations: Ollama, hashing fallback."""

    dim: int

    async def embed(self, text: str) -> list[float]: ...


@runtime_checkable
class MemoryStore(Protocol):
    async def remember(self, text: str, *, kind: str = "fact") -> int: ...

    async def recall(self, query: str, *, limit: int = 5) -> list[MemoryItem]: ...

    async def all_memories(self, *, limit: int = 200) -> list[MemoryItem]: ...

    async def forget(self, memory_id: int) -> bool: ...

    async def get_profile(self, key: str) -> str | None: ...

    async def set_profile(self, key: str, value: str) -> None: ...

    async def close(self) -> None: ...
