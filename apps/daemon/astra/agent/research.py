"""Research pipeline — decompose → search → fetch → synthesize with citations.

The plan's `research` subgraph (§2.4) as a typed line, same style as the
conversation pipeline. Every stage publishes events the desktop UI will
render as live source cards; the synthesize step streams tokens so the
voice loop speaks the answer as it forms.

Plan §6 rule: anything claimed from the web carries its source.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from astra.api.events import Broker, get_broker
from astra.llm import ChatMessage, LLMRouter
from astra.observability.logging import get_logger
from astra.tools.web_fetch import FetchedPage, WebFetcher
from astra.tools.web_search import SearchProvider, SearchResult

_log = get_logger(__name__)

_MAX_QUERIES = 3
_RESULTS_PER_QUERY = 5
_PAGES_TO_READ = 4

_DECOMPOSE_PROMPT = """\
Turn the user's request into 1-{max_queries} web search queries that together
cover what's needed to answer well. Keep each query short and concrete.
Reply with ONLY this JSON: {{"queries": ["...", ...]}}"""

_SYNTHESIZE_PROMPT = """\
You are Astra, answering from web research. You have numbered sources below.

Rules:
- Answer from the sources. If they don't cover something, say so briefly.
- Cite inline with [1], [2] right after the claims they support.
- Open with the direct answer in 1-2 spoken-friendly sentences, THEN give
  the useful details (a short structure is fine for plans/comparisons).
- Stay tight. No preamble, no "based on my research".

{sources}"""


@dataclass(slots=True)
class ResearchReport:
    """Filled in as the pipeline runs; `sources` is final before streaming."""

    queries: list[str] = field(default_factory=list)
    sources: list[SearchResult] = field(default_factory=list)
    pages: list[FetchedPage] = field(default_factory=list)


class ResearchPipeline:
    def __init__(
        self,
        router: LLMRouter,
        search: SearchProvider,
        fetcher: WebFetcher,
        *,
        broker: Broker | None = None,
    ) -> None:
        self._router = router
        self._search = search
        self._fetcher = fetcher
        self._broker = broker or get_broker()

    async def run(self, question: str) -> tuple[ResearchReport, AsyncIterator[str]]:
        """Gather sources, then return (report, answer-token stream)."""
        report = ResearchReport()

        # ---- decompose -----------------------------------------------------
        report.queries = await self._decompose(question)
        await self._broker.publish(
            {"type": "research.started", "question": question, "queries": report.queries}
        )

        # ---- search (queries in parallel, dedupe by URL) -------------------
        result_lists = await asyncio.gather(
            *(self._search.search(q, limit=_RESULTS_PER_QUERY) for q in report.queries),
            return_exceptions=True,
        )
        seen: set[str] = set()
        for results in result_lists:
            if isinstance(results, BaseException):
                _log.warning("research.search_failed", error=str(results))
                continue
            for result in results:
                if result.url not in seen:
                    seen.add(result.url)
                    report.sources.append(result)
        for source in report.sources:
            await self._broker.publish(
                {"type": "research.source_found", "title": source.title, "url": source.url}
            )

        # ---- fetch top pages ------------------------------------------------
        to_read = [s.url for s in report.sources[:_PAGES_TO_READ]]
        report.pages = await self._fetcher.fetch_many(to_read)
        for page in report.pages:
            await self._broker.publish(
                {"type": "research.page_read", "url": page.url, "chars": len(page.text)}
            )
        _log.info(
            "research.gathered",
            queries=len(report.queries),
            sources=len(report.sources),
            pages=len(report.pages),
        )

        # ---- synthesize (streamed by the caller) ----------------------------
        return report, self._synthesize(question, report)

    # ------------------------------------------------------------------ steps

    async def _decompose(self, question: str) -> list[str]:
        messages: list[ChatMessage] = [
            {"role": "system", "content": _DECOMPOSE_PROMPT.format(max_queries=_MAX_QUERIES)},
            {"role": "user", "content": question},
        ]
        try:
            raw = await self._router.complete(
                messages, tier="fast", temperature=0.0, max_tokens=200
            )
            start, end = raw.find("{"), raw.rfind("}")
            queries = json.loads(raw[start : end + 1])["queries"]
            cleaned = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
            if cleaned:
                return cleaned[:_MAX_QUERIES]
        except Exception as exc:
            _log.warning("research.decompose_failed", error=str(exc))
        return [question]

    async def _synthesize(self, question: str, report: ResearchReport) -> AsyncIterator[str]:
        blocks: list[str] = []
        by_url = {page.url: page for page in report.pages}
        for index, source in enumerate(report.sources[:_PAGES_TO_READ], start=1):
            page = by_url.get(source.url)
            body = page.text if page else source.snippet
            blocks.append(f"[{index}] {source.title} — {source.url}\n{body}")

        if not blocks:
            yield "I couldn't reach any sources for that just now. Want me to try again?"
            return

        messages: list[ChatMessage] = [
            {"role": "system", "content": _SYNTHESIZE_PROMPT.format(sources="\n\n".join(blocks))},
            {"role": "user", "content": question},
        ]
        async for token in self._router.stream(messages, tier="heavy", max_tokens=900):
            yield token
