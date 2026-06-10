"""POST /chat — agent wiring and event publication."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from astra.voice.stages import AgentInput


class CannedAgent:
    def __init__(self) -> None:
        self.turns: list[AgentInput] = []

    async def respond(self, turn: AgentInput) -> AsyncIterator[str]:
        self.turns.append(turn)
        yield "hello "
        yield "from astra"


def test_chat_returns_joined_reply(client: TestClient) -> None:
    agent = CannedAgent()
    client.app.state.agent = agent  # type: ignore[attr-defined]

    r = client.post("/chat", json={"text": "hi"})
    assert r.status_code == 200
    assert r.json() == {"reply": "hello from astra", "sources": []}
    assert agent.turns[0].text == "hi"


def test_chat_passes_history(client: TestClient) -> None:
    agent = CannedAgent()
    client.app.state.agent = agent  # type: ignore[attr-defined]

    history = ["user: one", "astra: two"]
    r = client.post("/chat", json={"text": "three", "history": history})
    assert r.status_code == 200
    assert agent.turns[0].history == history


def test_chat_503_when_agent_missing(client: TestClient) -> None:
    if hasattr(client.app.state, "agent"):  # type: ignore[attr-defined]
        del client.app.state.agent  # type: ignore[attr-defined]
    r = client.post("/chat", json={"text": "hi"})
    assert r.status_code == 503


def test_chat_rejects_empty_text(client: TestClient) -> None:
    r = client.post("/chat", json={"text": ""})
    assert r.status_code == 422
