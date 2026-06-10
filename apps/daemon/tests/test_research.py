"""Phase 4 — research pipeline, routing, search providers, /chat sources."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import respx

from astra.agent.conversation import ConversationAgent
from astra.agent.research import ResearchPipeline
from astra.api.events import Broker
from astra.llm.router import LLMRouter
from astra.llm.types import ChatMessage, ModelTier
from astra.tools.web_fetch import FetchedPage, WebFetcher
from astra.tools.web_search import SearchResult, SearXNGSearch
from astra.voice.events import EmotionPayload
from astra.voice.stages import AgentInput

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class ResearchFakeRouter(LLMRouter):
    """Dispatches on the system prompt: decompose / route / synthesize."""

    def __init__(self) -> None:
        self.synthesize_system: str | None = None

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        tier: ModelTier = "heavy",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        system = messages[0]["content"]
        if "web search queries" in system:
            yield json.dumps({"queries": ["pondicherry weekend budget", "pondicherry hotels"]})
        elif '"route"' in system:
            yield json.dumps({"route": "research"})
        else:
            self.synthesize_system = system
            yield "Two nights in White Town fits the budget [1]."


class FakeSearch:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return [
            SearchResult(title="Pondy on a budget", url="https://a.example/1", snippet="..."),
            SearchResult(title="Where to stay", url="https://b.example/2", snippet="..."),
        ]


class FakeFetcher(WebFetcher):
    def __init__(self) -> None:  # no http client
        self.fetched: list[str] = []

    async def fetch_many(self, urls: list[str]) -> list[FetchedPage]:
        self.fetched = urls
        return [FetchedPage(url=u, text=f"page content for {u}") for u in urls]


def _turn(text: str) -> AgentInput:
    return AgentInput(text=text, emotion=EmotionPayload(label="neutral", valence=0.0, arousal=0.3))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


async def test_pipeline_decomposes_searches_dedupes_and_cites() -> None:
    broker = Broker()
    router = ResearchFakeRouter()
    search = FakeSearch()
    pipeline = ResearchPipeline(router, search, FakeFetcher(), broker=broker)

    events: list[dict[str, object]] = []
    async with broker.subscribe() as q:
        report, answer = await pipeline.run("plan me a weekend in pondicherry under 15k")
        tokens = [t async for t in answer]
        while not q.empty():
            events.append(q.get_nowait())

    # Decomposed into the two fake queries, both searched.
    assert search.queries == ["pondicherry weekend budget", "pondicherry hotels"]
    # Two queries x same two results → deduped by URL to 2 sources.
    assert [s.url for s in report.sources] == ["https://a.example/1", "https://b.example/2"]
    # Pages fetched and injected into the synthesize context with [n] tags.
    assert router.synthesize_system is not None
    assert "[1] Pondy on a budget" in router.synthesize_system
    assert "page content for https://a.example/1" in router.synthesize_system
    # Streamed answer carries the citation.
    assert "".join(tokens).endswith("[1].")
    # Events for the UI: started + one per source + one per page read.
    types = [e["type"] for e in events]
    assert types.count("research.started") == 1
    assert types.count("research.source_found") == 2
    assert types.count("research.page_read") == 2


async def test_pipeline_handles_zero_sources_gracefully() -> None:
    class EmptySearch:
        async def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
            return []

    pipeline = ResearchPipeline(ResearchFakeRouter(), EmptySearch(), FakeFetcher())
    report, answer = await pipeline.run("anything")
    text = "".join([t async for t in answer])
    assert report.sources == []
    assert "couldn't reach any sources" in text


async def test_decompose_garbage_falls_back_to_question() -> None:
    class GarbageRouter(ResearchFakeRouter):
        async def stream(
            self,
            messages: list[ChatMessage],
            *,
            tier: ModelTier = "heavy",
            temperature: float | None = None,
            max_tokens: int | None = None,
        ) -> AsyncIterator[str]:
            if "web search queries" in messages[0]["content"]:
                yield "no json here, sorry"
            else:
                yield "ok"

    search = FakeSearch()
    pipeline = ResearchPipeline(GarbageRouter(), search, FakeFetcher())
    report, answer = await pipeline.run("original question")
    _ = [t async for t in answer]
    assert report.queries == ["original question"]
    assert search.queries == ["original question"]


# ---------------------------------------------------------------------------
# Agent routing
# ---------------------------------------------------------------------------


async def test_agent_routes_research_and_exposes_sources() -> None:
    router = ResearchFakeRouter()
    pipeline = ResearchPipeline(router, FakeSearch(), FakeFetcher())
    agent = ConversationAgent(router, persona_name="Astra", research=pipeline)

    reply = "".join(
        [t async for t in agent.respond(_turn("plan me a weekend in pondicherry under 15k?"))]
    )
    assert "[1]" in reply
    assert len(agent.last_sources) == 2
    assert agent.last_sources[0].url == "https://a.example/1"


async def test_agent_small_talk_skips_research_entirely() -> None:
    class ChatOnlyRouter(ResearchFakeRouter):
        async def stream(
            self,
            messages: list[ChatMessage],
            *,
            tier: ModelTier = "heavy",
            temperature: float | None = None,
            max_tokens: int | None = None,
        ) -> AsyncIterator[str]:
            assert '"route"' not in messages[0]["content"], "classifier must not run"
            yield "morning."

    router = ChatOnlyRouter()
    pipeline = ResearchPipeline(router, FakeSearch(), FakeFetcher())
    agent = ConversationAgent(router, persona_name="Astra", research=pipeline)

    reply = "".join([t async for t in agent.respond(_turn("good morning"))])
    assert reply == "morning."
    assert agent.last_sources == []


async def test_route_classifier_failure_uses_heuristics() -> None:
    class BrokenClassifierRouter(ResearchFakeRouter):
        async def stream(
            self,
            messages: list[ChatMessage],
            *,
            tier: ModelTier = "heavy",
            temperature: float | None = None,
            max_tokens: int | None = None,
        ) -> AsyncIterator[str]:
            system = messages[0]["content"]
            if '"route"' in system:
                yield "ERROR 500"
            elif "web search queries" in system:
                yield json.dumps({"queries": ["q"]})
            else:
                yield "answer [1]."

    router = BrokenClassifierRouter()
    pipeline = ResearchPipeline(router, FakeSearch(), FakeFetcher())
    agent = ConversationAgent(router, persona_name="Astra", research=pipeline)

    # "latest" is a research hint → heuristic routes to research.
    _ = "".join([t async for t in agent.respond(_turn("what is the latest on the metro line?"))])
    assert len(agent.last_sources) == 2


# ---------------------------------------------------------------------------
# Search providers / chat route
# ---------------------------------------------------------------------------


@respx.mock
async def test_searxng_provider_parses_results() -> None:
    respx.get("http://searx.test/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"title": "T1", "url": "https://one.example", "content": "C1"},
                    {"title": "T2", "url": "https://two.example", "content": "C2"},
                ]
            },
        )
    )
    provider = SearXNGSearch("http://searx.test")
    results = await provider.search("anything", limit=2)
    await provider.aclose()
    assert [r.url for r in results] == ["https://one.example", "https://two.example"]
    assert results[0].snippet == "C1"


def test_chat_route_returns_sources(client: object) -> None:
    from fastapi.testclient import TestClient  # noqa: PLC0415

    assert isinstance(client, TestClient)

    class SourcedAgent:
        def __init__(self) -> None:
            self.last_sources = [SearchResult(title="T", url="https://s.example", snippet="")]

        async def respond(self, turn: AgentInput) -> AsyncIterator[str]:
            yield "answer [1]."

    client.app.state.agent = SourcedAgent()  # type: ignore[attr-defined]
    response = client.post("/chat", json={"text": "find me something"})
    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "answer [1]."
    assert body["sources"] == [{"title": "T", "url": "https://s.example"}]
