"""Page fetching + article extraction.

trafilatura does the heavy lifting: HTML → clean article text, no
boilerplate, no service to run. Firecrawl (plan §2.6) remains the
documented upgrade if we ever need JS rendering — for the news sites,
blogs, and travel guides research actually hits, trafilatura is enough.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from astra.observability.logging import get_logger

_log = get_logger(__name__)

_TIMEOUT = httpx.Timeout(connect=4.0, read=8.0, write=5.0, pool=4.0)
_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0"

# Per-page cap — synthesize gets a handful of pages and a finite context.
_MAX_CHARS = 4_000


@dataclass(frozen=True, slots=True)
class FetchedPage:
    url: str
    text: str


class WebFetcher:
    """Fetch concurrently, extract politely, never raise."""

    def __init__(self, *, max_chars: int = _MAX_CHARS) -> None:
        self.max_chars = max_chars
        self._client = httpx.AsyncClient(
            timeout=_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": _UA},
        )

    async def fetch(self, url: str) -> FetchedPage | None:
        try:
            response = await self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            _log.info("fetch.failed", url=url, error=str(exc))
            return None

        text = await asyncio.to_thread(self._extract, response.text)
        if not text:
            _log.info("fetch.empty", url=url)
            return None
        return FetchedPage(url=url, text=text[: self.max_chars])

    async def fetch_many(self, urls: list[str]) -> list[FetchedPage]:
        pages = await asyncio.gather(*(self.fetch(u) for u in urls))
        return [p for p in pages if p is not None]

    @staticmethod
    def _extract(html: str) -> str:
        import trafilatura  # noqa: PLC0415 — heavy import, deferred

        return trafilatura.extract(html, include_comments=False) or ""

    async def aclose(self) -> None:
        await self._client.aclose()
