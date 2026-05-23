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
