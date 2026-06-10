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

from collections.abc import AsyncIterator

from astra.agent.persona import build_system_prompt
from astra.config import get_settings
from astra.llm import ChatMessage, LLMRouter, LLMUnavailableError, ModelTier
from astra.observability.logging import get_logger
from astra.voice.stages import AgentInput

_log = get_logger(__name__)

# Turns this short with no question mark are almost certainly small talk —
# not worth waking the 70B for.
_SMALL_TALK_MAX_WORDS = 4

_OFFLINE_APOLOGY = "I can't reach my reasoning models right now. Give me a moment and try again."


class ConversationAgent:
    """LLM-backed conversation with persona, tone awareness, and fallback."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        persona_name: str | None = None,
        user_name: str | None = None,
    ) -> None:
        self._router = router
        self._persona_name = persona_name or get_settings().persona_name
        self._user_name = user_name

    # ------------------------------------------------------------- pipeline

    async def respond(self, turn: AgentInput) -> AsyncIterator[str]:
        # perceive — the voice loop already attached text + emotion; nothing
        # to normalise yet (audio prosody features arrive with Phase 1c).
        # recall — Phase 3 will fetch memories from Mem0 here.
        memories: list[str] = []

        # route — pick the model tier.
        tier = self._route(turn)

        # reason + respond — one streamed LLM call carries both for now;
        # they split when Phase 4 adds tool use between them.
        messages = self._build_messages(turn, memories)
        _log.info("agent.turn", tier=tier, words=len(turn.text.split()))

        try:
            async for token in self._router.stream(messages, tier=tier):
                yield token
        except LLMUnavailableError:
            _log.warning("agent.llm_unavailable")
            yield _OFFLINE_APOLOGY

        # remember — Phase 3 will write salient facts to Mem0 here. The
        # voice loop keeps the rolling transcript history for us already.

    # ------------------------------------------------------------- steps

    @staticmethod
    def _route(turn: AgentInput) -> ModelTier:
        words = turn.text.split()
        if len(words) <= _SMALL_TALK_MAX_WORDS and "?" not in turn.text:
            return "fast"
        return "heavy"

    def _build_messages(self, turn: AgentInput, memories: list[str]) -> list[ChatMessage]:
        system = build_system_prompt(
            persona_name=self._persona_name,
            user_name=self._user_name,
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
