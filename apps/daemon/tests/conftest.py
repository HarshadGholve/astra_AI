"""Shared pytest fixtures."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Set the env BEFORE astra.config is imported so the lru_cache picks it up.
os.environ.setdefault("ASTRA_ENV", "test")
os.environ.setdefault("ASTRA_LOG_LEVEL", "warning")
# Tests drive the loop directly; the lifespan auto-start would only add noise.
os.environ.setdefault("ASTRA_VOICE_ENABLED", "false")
# Kill the Ollama reachability probe instantly (connection refused) so
# build_agent() deterministically picks EchoAgent regardless of the host.
os.environ.setdefault("ASTRA_OLLAMA_BASE_URL", "http://127.0.0.1:9")
# Blank any real API keys from the developer's .env — explicit env vars
# outrank the dotenv source, so tests never build real-keyed clients.
os.environ.setdefault("ASTRA_GROQ_API_KEY", "")
os.environ.setdefault("ASTRA_CEREBRAS_API_KEY", "")
# Memory tests build their own stores on tmp_path; the lifespan store would
# write SQLite into the real data dir.
os.environ.setdefault("ASTRA_MEMORY_ENABLED", "false")


@pytest.fixture(scope="session")
def app() -> FastAPI:
    # Imported here (not at module top) so the env vars above are applied
    # before astra.config.settings is first imported.
    from astra.api.app import create_app  # noqa: PLC0415

    return create_app()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_broker() -> Iterator[None]:
    """Each test gets a clean event broker."""
    from astra.api.events import reset_broker_for_tests  # noqa: PLC0415

    reset_broker_for_tests()
    yield
    reset_broker_for_tests()
