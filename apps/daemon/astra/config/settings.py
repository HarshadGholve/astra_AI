"""Runtime configuration via Pydantic Settings v2.

Resolution order, highest to lowest:
    1. environment variables prefixed with ASTRA_
    2. .env file at the daemon root
    3. defaults defined here
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DAEMON_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = DAEMON_ROOT.parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(DAEMON_ROOT / ".env"),
        env_prefix="ASTRA_",
        env_nested_delimiter="__",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ daemon
    env: Literal["dev", "prod", "test"] = "dev"
    host: str = "127.0.0.1"
    port: int = 8765
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    log_json: bool = False

    # ----------------------------------------------------------------- runtime
    data_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data",
        description="Local-only storage for models, sqlite, qdrant snapshots.",
    )

    # --------------------------------------------------------------- llm router
    groq_api_key: str | None = None
    cerebras_api_key: str | None = None
    ollama_base_url: str = "http://127.0.0.1:11434"

    llm_groq_base_url: str = "https://api.groq.com/openai/v1"
    llm_cerebras_base_url: str = "https://api.cerebras.ai/v1"

    # Model POOLS per tier (comma-separated in env). Groq's free-tier
    # limits are per model — separate TPM/RPD buckets — so a pool
    # multiplies effective quota: a 429 benches one model for a minute
    # while its siblings keep serving. Pool members chosen from the
    # free-tier table at console.groq.com/docs/rate-limits:
    #   llama-3.3-70b-versatile        1K RPD · 12K TPM · 100K TPD
    #   llama-4-scout-17b-16e-instruct 1K RPD · 30K TPM · 500K TPD
    #   openai/gpt-oss-120b            1K RPD ·  8K TPM · 200K TPD
    # NoDecode: pydantic-settings would otherwise JSON-decode list fields at
    # the env-source layer — before any validator runs — and crash on the
    # CSV syntax we document in .env.example.
    llm_fast_models: Annotated[list[str], NoDecode] = ["llama-3.1-8b-instant"]
    llm_heavy_models: Annotated[list[str], NoDecode] = [
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "openai/gpt-oss-120b",
    ]
    llm_cerebras_model: str = "llama3.3-70b"
    llm_ollama_model: str = "qwen2.5:3b-instruct"
    llm_temperature: float = 0.6
    # Replies are spoken aloud — cap them short by default.
    llm_max_tokens: int = 512

    @field_validator("llm_fast_models", "llm_heavy_models", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Accept both CSV (a,b,c) and JSON (["a","b"]) in env values."""
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                return json.loads(text)
            return [m.strip() for m in text.split(",") if m.strip()]
        return value

    user_name: str | None = None
    """How Astra addresses you. Optional; memory learns it from conversation."""

    # ---------------------------------------------------------------- research
    research_enabled: bool = True
    """Web research route: search (SearXNG when up, DuckDuckGo otherwise),
    read top pages, answer with citations."""

    # ----------------------------------------------------------------- memory
    memory_enabled: bool = True
    memory_embed_model: str = "nomic-embed-text"
    """Ollama embedding model for semantic recall. When absent, memory still
    works via lexical feature-hashing — just less clever about synonyms."""

    # --------------------------------------------------------------- self-hosted
    qdrant_url: str = "http://127.0.0.1:6333"
    searxng_url: str = "http://127.0.0.1:8888"
    firecrawl_url: str = "http://127.0.0.1:3002"

    # --------------------------------------------------------------- observability
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://127.0.0.1:3000"

    # ----------------------------------------------------------------- agent
    persona_name: str = "Astra"

    # ----------------------------------------------------------------- voice
    voice_enabled: bool = True
    """When false the daemon boots without spawning a VoiceLoop. Useful for
    headless test/CI runs and for users who only want the chat surface."""

    voice_silence_timeout_ms: int = 1_000
    voice_wake_grace_ms: int = 4_000
    voice_max_utterance_ms: int = 30_000

    voice_follow_up_ms: int = 6_000
    """After Astra replies, keep listening this long for continued
    conversation — no wake word needed. 0 = always require the wake word."""

    voice_mic_gain: float = 1.0
    """Software boost for quiet mics (2-4 typical). Run astra-mic-check
    to see whether you need it."""

    # When false, every stage stays on its synthetic implementation — useful
    # for development without the voice extra installed, and for CI.
    voice_use_real_adapters: bool = False
    voice_input_device: str | None = None
    voice_output_device: str | None = None

    voice_stt_backend: Literal["auto", "groq", "local"] = "auto"
    """auto = Groq Whisper when an API key is set (fast, ~300 ms), local
    faster-whisper otherwise. Set "local" to keep all audio on this machine."""

    # Per-adapter model knobs.
    voice_wake_model: str = "hey_jarvis"  # stock openWakeWord model
    # Field data: genuine wake attempts score 0.52-0.96 — at 0.5 half of
    # them are coin flips. 0.4 catches the marginal ones; false positives
    # only cost a chime.
    voice_wake_threshold: float = 0.4
    # Speech-START probability. Real laptop mics sit well below clean-speech
    # levels; 0.4 + the adapter's keep-hysteresis (0.6x) handles that.
    voice_vad_threshold: float = 0.4
    voice_stt_model: str = "distil-large-v3"
    voice_stt_compute_type: str = "int8"
    voice_stt_language: str | None = "en"
    voice_tts_model: str = "supertonic-3"
    voice_tts_voice: str = "F1"

    voice_tts_backend: Literal["auto", "groq", "local"] = "auto"
    """auto = expressive Groq Orpheus when an API key is set (free tier:
    100 requests/day), falling back to local Supertonic automatically on
    rate limits or errors. "local" keeps synthesis on this machine."""

    voice_tts_groq_model: str = "canopylabs/orpheus-v1-english"
    voice_tts_groq_voice: str = "hannah"

    @property
    def is_dev(self) -> bool:
        return self.env == "dev"

    @property
    def is_test(self) -> bool:
        return self.env == "test"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton — call from anywhere."""
    return Settings()
