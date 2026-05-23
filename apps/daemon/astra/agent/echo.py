"""Echo agent — the trivial Phase 1 brain.

Used to exercise the voice pipeline end-to-end before Phase 2 lands the real
LangGraph agent. It does just enough to feel alive:

  - Acknowledges what was said.
  - Names the tone it heard back at the user (proves the emotion path).
  - Streams tokens out as if generated, so the TTS path is exercised under
    the same backpressure characteristics as the real agent.

Replaced wholesale in Phase 2.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from astra.voice.stages import AgentInput


class EchoAgent:
    """Replies in short, plain sentences. Tokens stream word-by-word."""

    def __init__(self, *, token_delay_ms: int = 25) -> None:
        self._token_delay = token_delay_ms / 1000

    async def respond(self, turn: AgentInput) -> AsyncIterator[str]:
        reply = self._compose(turn)
        for token in self._tokenise(reply):
            yield token
            if self._token_delay:
                await asyncio.sleep(self._token_delay)

    def _compose(self, turn: AgentInput) -> str:
        text = turn.text.strip()
        if not text:
            return "I didn't catch that — say again?"

        label = turn.emotion["label"]
        # Lead with substance, not greeting filler. Tone reading lives in the
        # second clause so it doesn't dominate every reply.
        if label in {"neutral", "calm"}:
            return f"You said: {text!r}. Got it."
        if label in {"tired", "sad"}:
            return f"Heard you. You sound {label} — want to keep going, or pause?"
        if label in {"happy", "excited"}:
            return f"{text!r} — yeah, energy's up. What next?"
        if label == "angry":
            return f"Got it: {text!r}. Take a breath if you need one."
        return f"You said: {text!r}. (Tone: {label}.)"

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        # Word-level tokens, preserving trailing spaces — close enough to what
        # a real LLM stream looks like for the TTS path to behave naturally.
        words = text.split(" ")
        return [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
