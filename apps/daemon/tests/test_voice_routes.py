"""/voice/* routes."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_voice_state_when_disabled(client: TestClient) -> None:
    # voice_enabled=false in test env (set by conftest), so no loop attached.
    r = client.get("/voice/state")
    assert r.status_code == 200
    body = r.json()
    assert body["running"] is False
    assert body["state"] == "disabled"


def test_voice_wake_503_when_disabled(client: TestClient) -> None:
    r = client.post("/voice/wake")
    assert r.status_code == 503
    assert "not running" in r.json()["detail"]
