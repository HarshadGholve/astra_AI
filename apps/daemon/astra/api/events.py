"""In-process event bus.

A tiny async pub/sub the voice loop, agent loop, and proactive loop all publish
to. The WebSocket route subscribes and streams events to the desktop app.

Event shape is intentionally loose at this layer — typed event models can be
introduced when Phase 2 lands. For now: `{"type": str, ...payload}`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from astra.observability.logging import get_logger

_log = get_logger(__name__)

# Default queue size — caps memory if a slow subscriber falls behind.
# Picked to absorb ~5s of typical event volume; if it fills, the broker
# drops the slow subscriber rather than blocking publishers.
_QUEUE_MAX = 256


class Broker:
    """Single-process fan-out broker. Thread-unsafe by design (asyncio only)."""

    def __init__(self, queue_max: int = _QUEUE_MAX) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._queue_max = queue_max

    async def publish(self, event: Mapping[str, Any]) -> None:
        if not self._subscribers:
            return
        payload: dict[str, Any] = dict(event)
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                _log.warning("broker.subscriber_lagging", event_type=payload.get("type"))
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    @asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_max)
        self._subscribers.add(q)
        try:
            yield q
        finally:
            self._subscribers.discard(q)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


_broker: Broker | None = None


def get_broker() -> Broker:
    global _broker
    if _broker is None:
        _broker = Broker()
    return _broker


def reset_broker_for_tests() -> None:
    """Test helper — drops all subscribers."""
    global _broker
    _broker = Broker()
