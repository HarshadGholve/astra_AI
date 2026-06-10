"""Memory inspector endpoints — groundwork for the UI's Memory panel.

The plan (§2.5) requires memory to be visible and editable by the user.
These routes are what the desktop app's Memory panel will sit on.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from astra.memory.types import MemoryStore

router = APIRouter(prefix="/memory", tags=["memory"])


class MemoryOut(BaseModel):
    id: int
    text: str
    kind: str
    created_at: str


class ProfileOut(BaseModel):
    name: str | None


class RememberIn(BaseModel):
    text: str = Field(min_length=1, max_length=2_000)
    kind: str = Field(default="fact", pattern="^(fact|preference|event)$")


def _store(request: Request) -> MemoryStore:
    store: MemoryStore | None = getattr(request.app.state, "memory", None)
    if store is None:
        raise HTTPException(status_code=503, detail="memory is disabled")
    return store


@router.get("")
async def list_memories(request: Request) -> list[MemoryOut]:
    items = await _store(request).all_memories()
    return [MemoryOut(id=m.id, text=m.text, kind=m.kind, created_at=m.created_at) for m in items]


@router.post("")
async def add_memory(request: Request, body: RememberIn) -> MemoryOut:
    store = _store(request)
    memory_id = await store.remember(body.text, kind=body.kind)
    items = await store.all_memories(limit=1)
    if not items or items[0].id != memory_id:
        # Deduplicated against an existing memory — return that one.
        existing = next((m for m in await store.all_memories() if m.id == memory_id), None)
        if existing is None:
            raise HTTPException(status_code=500, detail="memory write failed")
        items = [existing]
    m = items[0]
    return MemoryOut(id=m.id, text=m.text, kind=m.kind, created_at=m.created_at)


@router.delete("/{memory_id}")
async def forget_memory(request: Request, memory_id: int) -> dict[str, bool]:
    deleted = await _store(request).forget(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="no such memory")
    return {"deleted": True}


@router.get("/profile")
async def get_profile(request: Request) -> ProfileOut:
    return ProfileOut(name=await _store(request).get_profile("name"))
