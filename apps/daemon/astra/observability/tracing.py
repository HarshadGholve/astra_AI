"""Langfuse tracing client.

Initialized lazily. If credentials are not configured, returns a no-op tracer
so call sites never need to branch on `if tracer:`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from astra.config import get_settings
from astra.observability.logging import get_logger

if TYPE_CHECKING:
    from langfuse import Langfuse

_log = get_logger(__name__)
_client: "Langfuse | _NullTracer | None" = None
_initialized = False


class _NullTracer:
    """No-op stand-in when Langfuse is unconfigured. Same surface as Langfuse client."""

    def trace(self, *_args: Any, **_kwargs: Any) -> _NullTracer:
        return self

    def span(self, *_args: Any, **_kwargs: Any) -> _NullTracer:
        return self

    def generation(self, *_args: Any, **_kwargs: Any) -> _NullTracer:
        return self

    def event(self, *_args: Any, **_kwargs: Any) -> _NullTracer:
        return self

    def update(self, *_args: Any, **_kwargs: Any) -> _NullTracer:
        return self

    def end(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def flush(self) -> None:
        return None


def init_tracing() -> None:
    """Idempotent — safe to call from app startup. Silent when not configured."""
    global _client, _initialized
    if _initialized:
        return
    _initialized = True

    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _log.info("langfuse.disabled", reason="missing credentials")
        _client = _NullTracer()
        return

    try:
        from langfuse import Langfuse  # noqa: PLC0415 — optional dep, deferred on purpose
    except ImportError:
        _log.warning("langfuse.import_failed")
        _client = _NullTracer()
        return

    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    _log.info("langfuse.enabled", host=settings.langfuse_host)


def get_tracer() -> "Langfuse | _NullTracer":
    if not _initialized:
        init_tracing()
    # _initialized is True past this point, so _client is non-None.
    return cast("Langfuse | _NullTracer", _client)
