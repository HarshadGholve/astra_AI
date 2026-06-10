"""/memory inspector routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from astra.memory.embedder import HashEmbedder
from astra.memory.store import SQLiteMemoryStore


def _attach_store(client: TestClient, tmp_path: Path) -> SQLiteMemoryStore:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite", HashEmbedder())
    client.app.state.memory = store  # type: ignore[attr-defined]
    return store


def test_memory_crud_via_routes(client: TestClient, tmp_path: Path) -> None:
    _attach_store(client, tmp_path)

    r = client.post("/memory", json={"text": "the user likes mangoes", "kind": "preference"})
    assert r.status_code == 200
    memory_id = r.json()["id"]

    r = client.get("/memory")
    assert r.status_code == 200
    assert any(m["id"] == memory_id for m in r.json())

    r = client.delete(f"/memory/{memory_id}")
    assert r.status_code == 200
    assert client.get("/memory").json() == []

    r = client.delete(f"/memory/{memory_id}")
    assert r.status_code == 404


def test_profile_route(client: TestClient, tmp_path: Path) -> None:
    import asyncio  # noqa: PLC0415

    store = _attach_store(client, tmp_path)
    assert client.get("/memory/profile").json() == {"name": None}

    asyncio.run(store.set_profile("name", "Harshad"))

    assert client.get("/memory/profile").json() == {"name": "Harshad"}


def test_memory_503_when_disabled(client: TestClient) -> None:
    if getattr(client.app.state, "memory", None) is not None:  # type: ignore[attr-defined]
        client.app.state.memory = None  # type: ignore[attr-defined]
    assert client.get("/memory").status_code == 503
    assert client.post("/memory", json={"text": "x"}).status_code == 503
