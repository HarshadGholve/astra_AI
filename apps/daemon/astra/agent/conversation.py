"""ConversationAgent — the Phase 2 brain.

Implements the same `Agent` protocol the echo agent does, so the voice loop
doesn't know the difference. Internally it runs the conversation pipeline
from IMPLEMENTATION_PLAN §2.4:

    perceive → recall → route → reason → respond → remember

For Phase 2 the pipeline is a straight line of typed async steps rather
than a LangGraph graph — see the decision note in the plan (§2.4). `recall`
and `remember` are stubs until Phase 3's memory lands; `route` is a cheap
heuristic that picks the model tier (an LLM-classifier route arrives with
Phase 4's research/plan subgraphs, when there are real branches to take).

If every LLM provider is down, the agent degrades to a short spoken apology
instead of raising — the voice loop must never go silent.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from astra.agent.persona import build_system_prompt
from astra.config import get_settings
from astra.llm import ChatMessage, LLMRouter, LLMUnavailableError, ModelTier
from astra.memory.extraction import extract_facts
from astra.observability.logging import get_logger
from astra.voice.stages import AgentInput

if TYPE_CHECKING:
    from astra.agent.research import ResearchPipeline
    from astra.memory.types import MemoryStore
    from astra.tools.web_search import SearchResult

_log = get_logger(__name__)

# Turns this short with no question mark are almost certainly small talk —
# not worth waking the 70B (or the route classifier) for.
_SMALL_TALK_MAX_WORDS = 4

_OFFLINE_APOLOGY = "I can't reach my reasoning models right now. Give me a moment and try again."

_ROUTE_PROMPT = """\
Classify the user's message. "research" = needs current/factual information
from the web (news, prices, places, products, plans involving real-world
options, anything time-sensitive or verifiable). "chat" = conversation,
opinions, things about the user themself, or anything answerable without
looking things up.
Reply with ONLY this JSON: {"route": "chat"} or {"route": "research"}"""

# Heuristic fallback when the classifier is unavailable or unparseable.
_RESEARCH_HINTS = (
    "search",
    "look up",
    "news",
    "latest",
    "price",
    "weather",
    "plan me",
    "plan a",
    "compare",
    "best ",
    "near me",
    "what's happening",
)


class ConversationAgent:
    """LLM-backed conversation with persona, tone awareness, and fallback."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        persona_name: str | None = None,
        user_name: str | None = None,
        memory: MemoryStore | None = None,
        research: ResearchPipeline | None = None,
    ) -> None:
        self._router = router
        self._persona_name = persona_name or get_settings().persona_name
        self._user_name = user_name
        self.memory = memory
        self.research = research
        # Sources backing the most recent reply (research turns only) —
        # the /chat route returns them; the UI renders them as cards.
        self.last_sources: list[SearchResult] = []
        # Background memorisation tasks — kept referenced so they survive,
        # awaited on aclose() so tests are deterministic.
        self._bg_tasks: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------- pipeline

    async def respond(self, turn: AgentInput) -> AsyncIterator[str]:
        # perceive — the voice loop already attached text + emotion; nothing
        # to normalise yet (audio prosody features arrive with Phase 1c).
        self.last_sources = []

        # recall — relevant memories + the user's name, if known.
        memories: list[str] = []
        user_name = self._user_name
        if self.memory is not None:
            items = await self.memory.recall(turn.text, limit=5)
            memories = [item.text for item in items]
            user_name = await self.memory.get_profile("name") or user_name

        # route — small talk goes straight to the fast model; everything
        # else asks the classifier whether the web is needed.
        words = len(turn.text.split())
        small_talk = words <= _SMALL_TALK_MAX_WORDS and "?" not in turn.text
        route = "chat" if small_talk else await self._classify_route(turn.text)
        tier: ModelTier = "fast" if small_talk else "heavy"
        _log.info("agent.turn", route=route, tier=tier, words=words, recalled=len(memories))

        reply_parts: list[str] = []
        try:
            if route == "research" and self.research is not None:
                report, answer = await self.research.run(turn.text)
                self.last_sources = report.sources
                async for token in answer:
                    reply_parts.append(token)
                    yield token
            else:
                messages = self._build_messages(turn, memories, user_name)
                async for token in self._router.stream(messages, tier=tier):
                    reply_parts.append(token)
                    yield token
        except LLMUnavailableError:
            _log.warning("agent.llm_unavailable")
            yield _OFFLINE_APOLOGY
            return

        # remember — extraction runs in the background so it never delays
        # the spoken reply.
        if self.memory is not None and reply_parts:
            task = asyncio.create_task(
                self._memorize(turn.text, "".join(reply_parts)),
                name="agent-memorize",
            )
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

    async def _classify_route(self, text: str) -> str:
        if self.research is None:
            return "chat"
        messages: list[ChatMessage] = [
            {"role": "system", "content": _ROUTE_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            raw = await self._router.complete(messages, tier="fast", temperature=0.0, max_tokens=20)
            start, end = raw.find("{"), raw.rfind("}")
            route = json.loads(raw[start : end + 1]).get("route", "")
            if route in ("chat", "research"):
                return str(route)
        except Exception as exc:
            _log.warning("agent.route_classify_failed", error=str(exc))
        lowered = text.lower()
        return "research" if any(h in lowered for h in _RESEARCH_HINTS) else "chat"

    async def aclose(self) -> None:
        """Wait for in-flight memorisation. Call on shutdown / in tests."""
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)

    async def _memorize(self, user_text: str, reply: str) -> None:
        assert self.memory is not None
        try:
            extraction = await extract_facts(self._router, user_text, reply)
            if extraction.name:
                await self.memory.set_profile("name", extraction.name)
            for fact in extraction.facts:
                await self.memory.remember(fact, kind="fact")
        except Exception as exc:
            _log.warning("agent.memorize_failed", error=str(exc))

    # ------------------------------------------------------------- steps

    @staticmethod
    def _route(turn: AgentInput) -> ModelTier:
        words = turn.text.split()
        if len(words) <= _SMALL_TALK_MAX_WORDS and "?" not in turn.text:
            return "fast"
        return "heavy"

    def _build_messages(
        self, turn: AgentInput, memories: list[str], user_name: str | None
    ) -> list[ChatMessage]:
        system = build_system_prompt(
            persona_name=self._persona_name,
            user_name=user_name,
            emotion=turn.emotion,
            memories=memories,
        )
        messages: list[ChatMessage] = [{"role": "system", "content": system}]

        # History arrives as "user: ..." / "astra: ..." lines from the loop.
        for line in turn.history:
            if line.startswith("user: "):
                messages.append({"role": "user", "content": line[6:]})
            elif line.startswith("astra: "):
                messages.append({"role": "assistant", "content": line[7:]})

        messages.append({"role": "user", "content": turn.text})
        return messages
