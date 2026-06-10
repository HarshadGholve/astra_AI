"""Select and construct the daemon's agent.

ConversationAgent needs at least one reachable LLM provider. We use it when
a cloud API key is configured, or when a local Ollama answers a quick probe.
Otherwise the echo agent keeps the pipeline alive — same graceful-fallback
pattern as the voice adapters, and the startup log says which brain is in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from astra.agent.conversation import ConversationAgent
from astra.agent.echo import EchoAgent
from astra.config import get_settings
from astra.llm import get_router
from astra.observability.logging import get_logger
from astra.voice.stages import Agent

if TYPE_CHECKING:
    from astra.memory.types import MemoryStore

_log = get_logger(__name__)


def _ollama_reachable(base_url: str) -> bool:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/version", timeout=1.5)
    except httpx.HTTPError:
        return False
    return response.status_code == 200


def build_agent(memory: MemoryStore | None = None) -> Agent:
    settings = get_settings()

    has_cloud = bool(settings.groq_api_key or settings.cerebras_api_key)
    has_local = _ollama_reachable(settings.ollama_base_url)

    if has_cloud or has_local:
        agent: Agent = ConversationAgent(
            get_router(),
            user_name=settings.user_name,
            memory=memory,
        )
        _log.info(
            "agent.built",
            brain="conversation",
            cloud=has_cloud,
            ollama=has_local,
            memory=memory is not None,
        )
        return agent

    _log.warning(
        "agent.built",
        brain="echo",
        reason="no LLM provider — set ASTRA_GROQ_API_KEY or start Ollama",
    )
    return EchoAgent()
