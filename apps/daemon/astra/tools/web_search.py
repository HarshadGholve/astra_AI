"""Web search providers.

Same philosophy as every other capability: a protocol, a zero-infra
default, and a self-hosted upgrade. DuckDuckGo (via the `ddgs` library)
works out of the box; SearXNG takes over automatically when its Docker
container is reachable — private, federated, no rate-limit anxiety.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from astra.observability.logging import get_logger

_log = get_logger(__name__)

_TIMEOUT = httpx.Timeout(connect=4.0, read=10.0, write=5.0, pool=4.0)


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@runtime_checkable
class SearchProvider(Protocol):
    async def search(self, query: str, *, limit: int = 5) -> list[SearchResult]: ...


class DDGSearch:
    """DuckDuckGo via `ddgs` — no API key, no infra. The default."""

    async def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        return await asyncio.to_thread(self._search_sync, query, limit)

    @staticmethod
    def _search_sync(query: str, limit: int) -> list[SearchResult]:
        from ddgs import DDGS  # noqa: PLC0415 — import at call site, lib does I/O setup

        raw: list[dict[str, Any]] = list(DDGS().text(query, max_results=limit))
        return [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("href", "")),
                snippet=str(r.get("body", "")),
            )
            for r in raw
            if r.get("href")
        ]


class SearXNGSearch:
    """Self-hosted SearXNG — `docker compose up searxng` at the repo root."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=_TIMEOUT)

    async def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        response = await self._client.get(
            f"{self.base_url}/search",
            params={"q": query, "format": "json"},
        )
        response.raise_for_status()
        results = response.json().get("results", [])[:limit]
        return [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("url", "")),
                snippet=str(r.get("content", "")),
            )
            for r in results
            if r.get("url")
        ]

    async def aclose(self) -> None:
        await self._client.aclose()


def build_search(searxng_url: str | None = None) -> SearchProvider:
    """SearXNG when reachable, DuckDuckGo otherwise."""
    if searxng_url:
        try:
            probe = httpx.get(f"{searxng_url.rstrip('/')}/", timeout=1.5)
            if probe.status_code < 500:
                _log.info("search.provider", impl="searxng", url=searxng_url)
                return SearXNGSearch(searxng_url)
        except httpx.HTTPError:
            pass
    _log.info("search.provider", impl="duckduckgo")
    return DDGSearch()
