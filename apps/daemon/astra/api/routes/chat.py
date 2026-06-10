"""Text chat endpoint.

The same brain the voice loop uses, reachable without a microphone:

    curl -s localhost:8765/chat -X POST -H 'content-type: application/json' \
         -d '{"text": "hey astra"}'

Tokens are also published to the broker as `agent.token` events while the
reply generates, so a connected desktop app streams it live; the HTTP
response carries the complete reply once finished.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from astra.api.events import get_broker
from astra.voice.events import AgentTokenEvent, EmotionPayload
from astra.voice.stages import Agent, AgentInput

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8_000)
    history: list[str] = Field(
        default_factory=list,
        description='Prior turns as "user: ..." / "astra: ..." lines.',
        max_length=64,
    )


class SourceOut(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    reply: str
    sources: list[SourceOut] = []


@router.post("/chat")
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    agent: Agent | None = getattr(request.app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="agent not ready")

    broker = get_broker()
    turn = AgentInput(
        text=body.text,
        emotion=EmotionPayload(label="neutral", valence=0.0, arousal=0.3),
        history=body.history,
    )

    tokens: list[str] = []
    async for token in agent.respond(turn):
        tokens.append(token)
        await broker.publish(AgentTokenEvent(type="agent.token", text=token, done=False))
    await broker.publish(AgentTokenEvent(type="agent.token", text="", done=True))

    # Research turns carry their sources (plan §6: cite or stay quiet).
    sources = [SourceOut(title=s.title, url=s.url) for s in getattr(agent, "last_sources", [])]
    return ChatResponse(reply="".join(tokens), sources=sources)
