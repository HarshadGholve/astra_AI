"""Conversation agents.

Phase 1: `EchoAgent` — trivial echo, proves the voice pipeline.
Phase 2: LangGraph agent will replace EchoAgent behind the same protocol.
"""

from astra.agent.echo import EchoAgent

__all__ = ["EchoAgent"]
