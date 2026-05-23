"""WebSocket protocol — Phase 0 surface."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_ws_sends_welcome_on_connect(client: TestClient) -> None:
    with client.websocket_connect("/ws") as websocket:
        msg = websocket.receive_json()
        assert msg["type"] == "welcome"
        assert msg["phase"] == 0
        assert "version" in msg


def test_ws_ping_pong(client: TestClient) -> None:
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()  # welcome
        websocket.send_json({"type": "ping"})
        assert websocket.receive_json() == {"type": "pong"}


def test_ws_unknown_message_returns_error(client: TestClient) -> None:
    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()  # welcome
        websocket.send_json({"type": "do-the-impossible"})
        msg = websocket.receive_json()
        assert msg["type"] == "error"
        assert msg["code"] == "unknown_message_type"
        assert msg["received"] == "do-the-impossible"
