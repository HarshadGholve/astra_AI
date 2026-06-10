"""Salience extraction — what's worth remembering from a turn.

One fast-tier LLM call per exchange decides what (if anything) to keep.
The model returns strict JSON; anything unparseable means "remember
nothing" — memory must never break a conversation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from astra.llm import ChatMessage, LLMRouter, LLMUnavailableError
from astra.observability.logging import get_logger

_log = get_logger(__name__)

_EXTRACTION_PROMPT = """\
You extract durable facts about the user from one exchange with their \
assistant. Only things worth remembering weeks from now: stable preferences, \
biographical facts, ongoing projects, relationships, commitments. NOT \
small talk, NOT one-off requests, NOT things the assistant said.

Reply with ONLY this JSON, nothing else:
{"facts": ["<short third-person fact>", ...], "name": "<user's name if they stated it, else null>"}

If nothing is worth remembering: {"facts": [], "name": null}"""


@dataclass(slots=True)
class Extraction:
    facts: list[str] = field(default_factory=list)
    name: str | None = None


async def extract_facts(router: LLMRouter, user_text: str, reply: str) -> Extraction:
    messages: list[ChatMessage] = [
        {"role": "system", "content": _EXTRACTION_PROMPT},
        {
            "role": "user",
            "content": f"User said: {user_text}\nAssistant replied: {reply}",
        },
    ]
    try:
        raw = await router.complete(messages, tier="fast", temperature=0.0, max_tokens=300)
    except LLMUnavailableError:
        return Extraction()

    return _parse(raw)


def _parse(raw: str) -> Extraction:
    # Models love wrapping JSON in code fences; strip generously.
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return Extraction()
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        _log.warning("memory.extraction_unparseable", raw=raw[:120])
        return Extraction()

    facts = [f.strip() for f in data.get("facts", []) if isinstance(f, str) and f.strip()]
    name = data.get("name")
    return Extraction(
        facts=facts[:5],  # cap per turn — a chat is not a biography
        name=name.strip() if isinstance(name, str) and name.strip() else None,
    )
