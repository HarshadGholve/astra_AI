"""ConversationAgent pipeline — fake router, no network."""

from __future__ import annotations

from collections.abc import AsyncIterator

from astra.agent.conversation import ConversationAgent
from astra.llm.router import LLMRouter, LLMUnavailableError
from astra.llm.types import ChatMessage, ModelTier
from astra.voice.events import EmotionPayload
from astra.voice.stages import AgentInput


class FakeRouter(LLMRouter):
    """Captures the call and plays back canned tokens."""

    def __init__(self, *, tokens: list[str] | None = None, fail: bool = False) -> None:
        # Deliberately skip super().__init__ — no HTTP client needed.
        self.tokens = tokens or ["Hey", " there."]
        self.fail = fail
        self.calls: list[tuple[list[ChatMessage], ModelTier]] = []

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        tier: ModelTier = "heavy",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append((messages, tier))
        if self.fail:
            raise LLMUnavailableError("test: all providers down")
        for token in self.tokens:
            yield token


def _turn(
    text: str,
    *,
    label: str = "neutral",
    history: list[str] | None = None,
) -> AgentInput:
    return AgentInput(
        text=text,
        emotion=EmotionPayload(label=label, valence=-0.3, arousal=0.2),
        history=history or [],
    )


async def test_streams_router_tokens() -> None:
    router = FakeRouter(tokens=["A", "B"])
    agent = ConversationAgent(router, persona_name="Astra")
    out = [t async for t in agent.respond(_turn("tell me something interesting?"))]
    assert out == ["A", "B"]


async def test_persona_and_user_text_in_messages() -> None:
    router = FakeRouter()
    agent = ConversationAgent(router, persona_name="Astra", user_name="Harshad")
    _ = [t async for t in agent.respond(_turn("what's the plan for today?"))]

    messages, _tier = router.calls[0]
    assert messages[0]["role"] == "system"
    assert "Astra" in messages[0]["content"]
    assert "Harshad" in messages[0]["content"]
    assert "Certainly!" in messages[0]["content"]  # banned-phrase list is present
    assert messages[-1] == {"role": "user", "content": "what's the plan for today?"}


async def test_emotion_injected_when_not_neutral() -> None:
    router = FakeRouter()
    agent = ConversationAgent(router, persona_name="Astra")
    _ = [t async for t in agent.respond(_turn("long day, honestly kind of beat", label="tired"))]
    system = router.calls[0][0][0]["content"]
    assert "sounds tired" in system


async def test_history_lines_become_chat_messages() -> None:
    router = FakeRouter()
    agent = ConversationAgent(router, persona_name="Astra")
    history = ["user: hello", "astra: hey, what's up?"]
    _ = [t async for t in agent.respond(_turn("remind me what I said?", history=history))]

    messages, _tier = router.calls[0]
    assert {"role": "user", "content": "hello"} in messages
    assert {"role": "assistant", "content": "hey, what's up?"} in messages


async def test_route_small_talk_uses_fast_tier() -> None:
    router = FakeRouter()
    agent = ConversationAgent(router, persona_name="Astra")
    _ = [t async for t in agent.respond(_turn("good morning"))]
    assert router.calls[0][1] == "fast"

    _ = [t async for t in agent.respond(_turn("plan me a weekend in Pondicherry under 15k"))]
    assert router.calls[1][1] == "heavy"


async def test_offline_yields_graceful_apology() -> None:
    router = FakeRouter(fail=True)
    agent = ConversationAgent(router, persona_name="Astra")
    out = "".join([t async for t in agent.respond(_turn("are you there?"))])
    assert "can't reach" in out
