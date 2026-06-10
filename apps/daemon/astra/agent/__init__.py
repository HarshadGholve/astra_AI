"""Conversation agents.

`build_agent()` picks the brain: ConversationAgent (LLM-backed, Phase 2)
when a provider is reachable, EchoAgent (Phase 1) otherwise. Both sit
behind the same `Agent` protocol from astra.voice.stages.
"""

from astra.agent.build import build_agent
from astra.agent.conversation import ConversationAgent
from astra.agent.echo import EchoAgent

__all__ = ["ConversationAgent", "EchoAgent", "build_agent"]
