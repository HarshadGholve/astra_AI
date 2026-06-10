"""LLM router — one client, three providers, transparent fallback.

Groq (primary), Cerebras (backup), and Ollama (offline) all speak the
OpenAI chat-completions protocol, so the router is a single httpx client
pointed at different base URLs. No provider SDKs.

Fallback policy (from IMPLEMENTATION_PLAN §2.3):
  - Providers are tried in priority order; a failed call moves to the next.
  - Three failures within 30 s puts a provider in a 5-minute cooldown.
  - Serving from Ollama sets `degraded` so the UI can show a quiet badge.

Every completion is traced to Langfuse when configured (no-op otherwise).
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from astra.config import get_settings
from astra.llm.types import ChatMessage, ModelTier
from astra.observability.logging import get_logger
from astra.observability.tracing import get_tracer

_log = get_logger(__name__)

# Failure-window policy.
_FAILURE_WINDOW_S = 30.0
_FAILURES_TO_COOL = 3
_COOLDOWN_S = 300.0

# First token should arrive well under 2 s; allow slow generations to finish.
_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)


class LLMUnavailableError(RuntimeError):
    """Every configured provider failed or is cooling down."""


# Rate-limit cooldown for a single model slot (per-model TPM/RPM windows
# are one minute on Groq, so a minute on the bench is the natural unit).
_RATE_LIMIT_COOLDOWN_S = 60.0


@dataclass(slots=True)
class ModelSlot:
    """One concrete model within a provider, with its own rate-limit state.

    Groq's free-tier limits are PER MODEL (separate TPM/RPD buckets), so
    spreading a tier across several models multiplies the effective quota.
    A slot that returns 429 cools down alone; its siblings keep serving.
    """

    name: str
    cooldown_until: float = 0.0

    def available(self, now: float) -> bool:
        return now >= self.cooldown_until

    def cool(self, now: float, *, seconds: float = _RATE_LIMIT_COOLDOWN_S) -> None:
        self.cooldown_until = now + seconds


@dataclass(slots=True)
class Provider:
    """One OpenAI-compatible endpoint plus its per-tier model pools."""

    name: str
    base_url: str
    api_key: str | None
    fast_models: list[ModelSlot]
    heavy_models: list[ModelSlot]

    # Provider-level failure tracking (connect errors, 5xx) — mutated by
    # the router. Rate limits are tracked per ModelSlot instead.
    failure_times: list[float] = field(default_factory=list)
    cooldown_until: float = 0.0

    def slots_for(self, tier: ModelTier) -> list[ModelSlot]:
        return self.fast_models if tier == "fast" else self.heavy_models

    def available(self, now: float) -> bool:
        return now >= self.cooldown_until

    def record_failure(self, now: float) -> None:
        self.failure_times = [t for t in self.failure_times if now - t < _FAILURE_WINDOW_S]
        self.failure_times.append(now)
        if len(self.failure_times) >= _FAILURES_TO_COOL:
            self.cooldown_until = now + _COOLDOWN_S
            self.failure_times.clear()
            _log.warning("llm.provider_cooldown", provider=self.name, seconds=_COOLDOWN_S)

    def record_success(self) -> None:
        self.failure_times.clear()


def _slots(models: list[str]) -> list[ModelSlot]:
    return [ModelSlot(name=m) for m in models]


def _build_providers() -> list[Provider]:
    """Provider priority list from settings. Order matters."""
    s = get_settings()
    providers: list[Provider] = []
    if s.groq_api_key:
        providers.append(
            Provider(
                name="groq",
                base_url=s.llm_groq_base_url,
                api_key=s.groq_api_key,
                fast_models=_slots(s.llm_fast_models),
                heavy_models=_slots(s.llm_heavy_models),
            )
        )
    if s.cerebras_api_key:
        providers.append(
            Provider(
                name="cerebras",
                base_url=s.llm_cerebras_base_url,
                api_key=s.cerebras_api_key,
                fast_models=_slots([s.llm_cerebras_model]),
                heavy_models=_slots([s.llm_cerebras_model]),
            )
        )
    # Ollama is always in the list — it fails fast at request time when the
    # server isn't running, and the router just moves on (or raises if it
    # was the last hope, which is the correct signal for "fully offline").
    providers.append(
        Provider(
            name="ollama",
            base_url=f"{s.ollama_base_url.rstrip('/')}/v1",
            api_key=None,
            fast_models=_slots([s.llm_ollama_model]),
            heavy_models=_slots([s.llm_ollama_model]),
        )
    )
    return providers


class LLMRouter:
    """Streams chat completions, falling through providers on failure."""

    def __init__(self, providers: list[Provider] | None = None) -> None:
        self.providers = providers if providers is not None else _build_providers()
        self.degraded = False  # true while the last call was served by ollama
        self._client = httpx.AsyncClient(timeout=_TIMEOUT)
        _log.info("llm.router_ready", providers=[p.name for p in self.providers])

    async def aclose(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------ api

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        tier: ModelTier = "heavy",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield response tokens; transparently falls through providers.

        Fallback only happens before the first token — once a provider has
        started streaming, a mid-stream error surfaces to the caller (we
        can't un-say half a reply).
        """
        s = get_settings()
        temperature = s.llm_temperature if temperature is None else temperature
        max_tokens = s.llm_max_tokens if max_tokens is None else max_tokens

        now = time.monotonic()
        candidates = [p for p in self.providers if p.available(now)]
        if not candidates:
            # Everything is cooling down — desperate times: ignore cooldowns.
            candidates = list(self.providers)

        last_error: Exception | None = None
        for provider in candidates:
            for slot in provider.slots_for(tier):
                if not slot.available(time.monotonic()):
                    continue
                # Typed as Any: langfuse v2's `.generation` isn't in the v3
                # stubs, and the _NullTracer mirrors whatever surface we use.
                tracer: Any = get_tracer()
                generation = tracer.generation(
                    name=f"chat.{tier}",
                    model=slot.name,
                    input=messages,
                    metadata={"provider": provider.name},
                )
                try:
                    stream = self._stream_from(
                        provider, slot.name, messages, temperature, max_tokens
                    )
                    first = await anext(stream)
                except StopAsyncIteration:
                    # Empty-but-successful stream: a valid empty reply.
                    provider.record_success()
                    self._note_serving(provider)
                    generation.end(output="")
                    return
                except httpx.HTTPStatusError as exc:
                    generation.end(output=f"[error: {exc}]")
                    last_error = exc
                    if exc.response.status_code == 429:
                        # Rate limit is per model — bench this slot only and
                        # try its sibling, staying on the same provider.
                        slot.cool(time.monotonic())
                        _log.warning(
                            "llm.model_rate_limited",
                            provider=provider.name,
                            model=slot.name,
                        )
                        continue
                    provider.record_failure(time.monotonic())
                    _log.warning("llm.provider_failed", provider=provider.name, error=str(exc))
                    break  # non-429 HTTP error → next provider
                except Exception as exc:
                    provider.record_failure(time.monotonic())
                    generation.end(output=f"[error: {exc}]")
                    _log.warning("llm.provider_failed", provider=provider.name, error=str(exc))
                    last_error = exc
                    break  # connect/timeout → next provider

                # First token arrived — this slot owns the rest of the turn.
                provider.record_success()
                self._note_serving(provider)
                collected: list[str] = [first]
                yield first
                async for token in stream:
                    collected.append(token)
                    yield token
                generation.end(output="".join(collected))
                return

        raise LLMUnavailableError(f"all providers failed (last: {last_error})") from last_error

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        tier: ModelTier = "heavy",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        parts = [
            token
            async for token in self.stream(
                messages, tier=tier, temperature=temperature, max_tokens=max_tokens
            )
        ]
        return "".join(parts)

    # ----------------------------------------------------------------- internals

    def _note_serving(self, provider: Provider) -> None:
        was_degraded = self.degraded
        self.degraded = provider.name == "ollama" and len(self.providers) > 1
        if self.degraded and not was_degraded:
            _log.warning("llm.degraded_mode", provider=provider.name)
        elif was_degraded and not self.degraded:
            _log.info("llm.degraded_mode_cleared", provider=provider.name)

    async def _stream_from(
        self,
        provider: Provider,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        headers = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        async with self._client.stream(
            "POST",
            f"{provider.base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content


# ---------------------------------------------------------------------------
# Module-level singleton — the daemon shares one router (and one connection
# pool) across the voice loop and the /chat route.
# ---------------------------------------------------------------------------

_router: LLMRouter | None = None


def get_router() -> LLMRouter:
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router


async def close_router() -> None:
    """Close the shared router's connection pool. Call on daemon shutdown.

    Clears the singleton so a subsequent get_router() builds a fresh one —
    matters for tests, where each app lifespan runs on a new event loop.
    """
    global _router
    if _router is not None:
        await _router.aclose()
        _router = None
