"""Memory layer — store, embedders, extraction, and the Phase 3 exit
criterion: tell Astra your name today, she greets you by name tomorrow."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from astra.agent.conversation import ConversationAgent
from astra.llm.router import LLMRouter
from astra.llm.types import ChatMessage, ModelTier
from astra.memory.embedder import HashEmbedder, cosine
from astra.memory.extraction import _parse
from astra.memory.store import SQLiteMemoryStore
from astra.voice.events import EmotionPayload
from astra.voice.stages import AgentInput

# ---------------------------------------------------------------------------
# Embedder + cosine
# ---------------------------------------------------------------------------


async def test_hash_embedder_similarity_ordering() -> None:
    e = HashEmbedder()
    coffee1 = await e.embed("the user loves strong filter coffee")
    coffee2 = await e.embed("user's coffee preference: filter coffee, strong")
    weather = await e.embed("it rained heavily in Pune last Tuesday")
    assert cosine(coffee1, coffee2) > cosine(coffee1, weather)


async def test_hash_embedder_deterministic() -> None:
    e = HashEmbedder()
    assert await e.embed("hello world") == await e.embed("hello world")


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(tmp_path / "memory.sqlite", HashEmbedder())


async def test_remember_and_recall(store: SQLiteMemoryStore) -> None:
    await store.remember("the user's dog is called Biscuit", kind="fact")
    await store.remember("the user works at ACL Digital", kind="fact")
    await store.remember("the user prefers tea over coffee", kind="preference")

    hits = await store.recall("what is the name of the user's dog?")
    assert hits
    assert "Biscuit" in hits[0].text


async def test_dedup_skips_near_identical(store: SQLiteMemoryStore) -> None:
    first = await store.remember("the user loves filter coffee")
    second = await store.remember("the user loves filter coffee")
    assert first == second
    assert len(await store.all_memories()) == 1


async def test_forget(store: SQLiteMemoryStore) -> None:
    memory_id = await store.remember("temporary fact")
    assert await store.forget(memory_id) is True
    assert await store.forget(memory_id) is False
    assert await store.all_memories() == []


async def test_profile_roundtrip(store: SQLiteMemoryStore) -> None:
    assert await store.get_profile("name") is None
    await store.set_profile("name", "Harshad")
    assert await store.get_profile("name") == "Harshad"
    await store.set_profile("name", "H.")
    assert await store.get_profile("name") == "H."


async def test_persistence_across_instances(tmp_path: Path) -> None:
    db = tmp_path / "memory.sqlite"
    store1 = SQLiteMemoryStore(db, HashEmbedder())
    await store1.remember("the user is learning the violin")
    await store1.set_profile("name", "Harshad")
    await store1.close()

    store2 = SQLiteMemoryStore(db, HashEmbedder())
    assert await store2.get_profile("name") == "Harshad"
    hits = await store2.recall("what instrument is the user learning?")
    assert hits and "violin" in hits[0].text
    await store2.close()


async def test_recall_filters_irrelevant(store: SQLiteMemoryStore) -> None:
    await store.remember("the user's favourite colour is teal")
    hits = await store.recall("completely unrelated quantum chromodynamics query")
    assert hits == []


# ---------------------------------------------------------------------------
# Extraction parsing
# ---------------------------------------------------------------------------


def test_parse_plain_json() -> None:
    out = _parse('{"facts": ["likes tea"], "name": "Harshad"}')
    assert out.facts == ["likes tea"]
    assert out.name == "Harshad"


def test_parse_fenced_json() -> None:
    out = _parse('```json\n{"facts": [], "name": null}\n```')
    assert out.facts == []
    assert out.name is None


def test_parse_garbage_returns_empty() -> None:
    out = _parse("I could not extract anything, sorry!")
    assert out.facts == []
    assert out.name is None


def test_parse_caps_facts_at_five() -> None:
    facts = json.dumps({"facts": [f"fact {i}" for i in range(10)], "name": None})
    assert len(_parse(facts).facts) == 5


# ---------------------------------------------------------------------------
# Exit criterion — name and preference survive a "session" boundary
# ---------------------------------------------------------------------------


class MemoryFakeRouter(LLMRouter):
    """Heavy tier: canned reply. Fast tier: canned extraction JSON."""

    def __init__(self, extraction: dict[str, object], reply: str = "Nice.") -> None:
        self.extraction = extraction
        self.reply = reply
        self.system_prompts: list[str] = []

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        tier: ModelTier = "heavy",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        if tier == "fast" and "extract durable facts" in messages[0]["content"].lower():
            yield json.dumps(self.extraction)
            return
        self.system_prompts.append(messages[0]["content"])
        yield self.reply


def _turn(text: str) -> AgentInput:
    return AgentInput(
        text=text,
        emotion=EmotionPayload(label="neutral", valence=0.0, arousal=0.3),
    )


async def test_name_and_preference_survive_sessions(tmp_path: Path) -> None:
    db = tmp_path / "memory.sqlite"

    # Session 1 — user introduces themself.
    store1 = SQLiteMemoryStore(db, HashEmbedder())
    router1 = MemoryFakeRouter(
        extraction={
            "facts": ["the user loves strong filter coffee"],
            "name": "Harshad",
        }
    )
    agent1 = ConversationAgent(router1, persona_name="Astra", memory=store1)
    _ = [
        t
        async for t in agent1.respond(
            _turn("hey, I'm Harshad — I basically run on strong filter coffee")
        )
    ]
    await agent1.aclose()  # waits for the background memorisation
    await store1.close()

    # Session 2 — fresh store instance on the same file, fresh agent.
    store2 = SQLiteMemoryStore(db, HashEmbedder())
    router2 = MemoryFakeRouter(extraction={"facts": [], "name": None})
    agent2 = ConversationAgent(router2, persona_name="Astra", memory=store2)
    # Note: with the hash embedder, recall needs lexical overlap with the
    # stored fact; the Ollama embedder handles paraphrases semantically.
    _ = [
        t
        async for t in agent2.respond(
            _turn("morning! where do I get good strong filter coffee around here?")
        )
    ]
    await agent2.aclose()

    system = router2.system_prompts[0]
    assert "Harshad" in system  # greeted by name
    assert "filter coffee" in system  # preference recalled into context
    await store2.close()
