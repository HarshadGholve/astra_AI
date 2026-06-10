"""LLM router — provider fallback, cooldown, SSE parsing. All HTTP mocked."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from astra.llm.router import LLMRouter, LLMUnavailableError, Provider
from astra.llm.types import ChatMessage

GROQ_URL = "https://api.groq.test/v1/chat/completions"
CEREBRAS_URL = "https://api.cerebras.test/v1/chat/completions"
OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"

MESSAGES: list[ChatMessage] = [{"role": "user", "content": "hi"}]


def _providers() -> list[Provider]:
    return [
        Provider(
            name="groq",
            base_url="https://api.groq.test/v1",
            api_key="gk",
            fast_model="fast-8b",
            heavy_model="heavy-70b",
        ),
        Provider(
            name="cerebras",
            base_url="https://api.cerebras.test/v1",
            api_key="ck",
            fast_model="cb-70b",
            heavy_model="cb-70b",
        ),
        Provider(
            name="ollama",
            base_url="http://127.0.0.1:11434/v1",
            api_key=None,
            fast_model="qwen",
            heavy_model="qwen",
        ),
    ]


def _sse(*tokens: str) -> str:
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) for t in tokens]
    lines.append("data: [DONE]")
    return "\n".join(lines) + "\n"


@respx.mock
async def test_streams_tokens_from_primary() -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(200, text=_sse("Hel", "lo")))
    router = LLMRouter(providers=_providers())
    try:
        out = [t async for t in router.stream(MESSAGES, tier="heavy")]
    finally:
        await router.aclose()
    assert out == ["Hel", "lo"]
    assert router.degraded is False


@respx.mock
async def test_falls_through_to_backup_on_500() -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(500))
    respx.post(CEREBRAS_URL).mock(return_value=httpx.Response(200, text=_sse("ok")))
    router = LLMRouter(providers=_providers())
    try:
        out = [t async for t in router.stream(MESSAGES)]
    finally:
        await router.aclose()
    assert out == ["ok"]


@respx.mock
async def test_degraded_flag_when_served_by_ollama() -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(500))
    respx.post(CEREBRAS_URL).mock(side_effect=httpx.ConnectError("down"))
    respx.post(OLLAMA_URL).mock(return_value=httpx.Response(200, text=_sse("local")))
    router = LLMRouter(providers=_providers())
    try:
        out = [t async for t in router.stream(MESSAGES)]
        assert out == ["local"]
        assert router.degraded is True
        # Primary recovers → degraded clears.
        respx.post(GROQ_URL).mock(return_value=httpx.Response(200, text=_sse("cloud")))
        out2 = [t async for t in router.stream(MESSAGES)]
        assert out2 == ["cloud"]
        assert router.degraded is False
    finally:
        await router.aclose()


@respx.mock
async def test_all_providers_down_raises() -> None:
    respx.post(GROQ_URL).mock(side_effect=httpx.ConnectError("x"))
    respx.post(CEREBRAS_URL).mock(side_effect=httpx.ConnectError("x"))
    respx.post(OLLAMA_URL).mock(side_effect=httpx.ConnectError("x"))
    router = LLMRouter(providers=_providers())
    try:
        with pytest.raises(LLMUnavailableError):
            _ = [t async for t in router.stream(MESSAGES)]
    finally:
        await router.aclose()


@respx.mock
async def test_three_failures_put_provider_in_cooldown() -> None:
    groq_route = respx.post(GROQ_URL).mock(return_value=httpx.Response(500))
    respx.post(CEREBRAS_URL).mock(return_value=httpx.Response(200, text=_sse("cb")))
    router = LLMRouter(providers=_providers())
    try:
        for _ in range(3):
            _ = [t async for t in router.stream(MESSAGES)]
        assert groq_route.call_count == 3
        # Groq is now cooling down — the next call must skip it entirely.
        _ = [t async for t in router.stream(MESSAGES)]
        assert groq_route.call_count == 3
        assert router.providers[0].cooldown_until > 0
    finally:
        await router.aclose()


@respx.mock
async def test_tier_selects_model() -> None:
    captured: dict[str, str] = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured["model"] = json.loads(request.content)["model"]
        return httpx.Response(200, text=_sse("x"))

    respx.post(GROQ_URL).mock(side_effect=_capture)
    router = LLMRouter(providers=_providers())
    try:
        _ = [t async for t in router.stream(MESSAGES, tier="fast")]
        assert captured["model"] == "fast-8b"
        _ = [t async for t in router.stream(MESSAGES, tier="heavy")]
        assert captured["model"] == "heavy-70b"
    finally:
        await router.aclose()


@respx.mock
async def test_complete_joins_stream() -> None:
    respx.post(GROQ_URL).mock(return_value=httpx.Response(200, text=_sse("a", "b", "c")))
    router = LLMRouter(providers=_providers())
    try:
        reply = await router.complete(MESSAGES)
    finally:
        await router.aclose()
    assert reply == "abc"
