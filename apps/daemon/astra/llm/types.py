"""Shared types for the LLM layer."""

from __future__ import annotations

from typing import Literal, TypedDict

Role = Literal["system", "user", "assistant"]

# Which class of model a call needs. The router maps tiers to concrete
# models per provider (see settings: llm_fast_model / llm_heavy_model).
ModelTier = Literal["fast", "heavy"]


class ChatMessage(TypedDict):
    role: Role
    content: str
