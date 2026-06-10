"""Runtime configuration via Pydantic Settings v2.

Resolution order, highest to lowest:
    1. environment variables prefixed with ASTRA_
    2. .env file at the daemon root
    3. defaults defined here
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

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
    llm_fast_model: str = "llama-3.1-8b-instant"
    llm_heavy_model: str = "llama-3.3-70b-versatile"
    llm_cerebras_model: str = "llama3.3-70b"
    llm_ollama_model: str = "qwen2.5:3b-instruct"
    llm_temperature: float = 0.6
    # Replies are spoken aloud — cap them short by default.
    llm_max_tokens: int = 512

    user_name: str | None = None
    """How Astra addresses you. Optional; memory learns it from conversation."""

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

    voice_wake_word: str = "hey-astra"
    voice_silence_timeout_ms: int = 800
    voice_wake_grace_ms: int = 4_000
    voice_max_utterance_ms: int = 30_000

    # When false, every stage stays on its synthetic implementation — useful
    # for development without the voice extra installed, and for CI.
    voice_use_real_adapters: bool = False
    voice_input_device: str | None = None
    voice_output_device: str | None = None

    # Per-adapter model knobs.
    voice_wake_model: str = "hey_jarvis"  # stock openWakeWord model
    voice_wake_threshold: float = 0.5
    voice_vad_threshold: float = 0.5
    voice_stt_model: str = "distil-large-v3"
    voice_stt_compute_type: str = "int8"
    voice_stt_language: str | None = "en"
    voice_tts_model: str = "supertonic-3"
    voice_tts_voice: str = "F1"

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
