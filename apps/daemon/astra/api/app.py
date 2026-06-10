"""FastAPI app factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from astra import __version__
from astra.agent import build_agent
from astra.api.routes import chat, health, memory, voice, ws
from astra.config import get_settings
from astra.memory import build_memory
from astra.observability import configure_logging, get_logger, init_tracing
from astra.voice import VoiceLoop
from astra.voice.build import build_voice_loop


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)
    init_tracing()

    log = get_logger(__name__)
    log.info(
        "daemon.startup",
        version=__version__,
        env=settings.env,
        host=settings.host,
        port=settings.port,
        voice_enabled=settings.voice_enabled,
    )

    # Memory + one brain, shared by the voice loop and the /chat route.
    store = build_memory()
    app.state.memory = store
    agent = build_agent(memory=store)
    app.state.agent = agent

    voice_loop: VoiceLoop | None = None
    if settings.voice_enabled:
        voice_loop = build_voice_loop(agent=agent)
        await voice_loop.start()
        app.state.voice_loop = voice_loop

    try:
        yield
    finally:
        if voice_loop is not None:
            await voice_loop.stop()
        aclose = getattr(agent, "aclose", None)
        if aclose is not None:
            await aclose()  # drain in-flight memorisation
        if store is not None:
            await store.close()
        from astra.llm.router import close_router  # noqa: PLC0415

        await close_router()
        log.info("daemon.shutdown")


def create_app() -> FastAPI:
    """Build and return the configured FastAPI app."""
    settings = get_settings()

    app = FastAPI(
        title="Smart Astra",
        version=__version__,
        description="Smart Astra daemon — voice + chat + agent + memory companion.",
        lifespan=_lifespan,
        docs_url="/docs" if settings.is_dev else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.is_dev else None,
    )

    # Desktop app (Tauri) connects from a non-http origin; permissive CORS is
    # fine here because the daemon binds to 127.0.0.1 only.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=False,
    )

    app.include_router(health.router)
    app.include_router(ws.router)
    app.include_router(voice.router)
    app.include_router(chat.router)
    app.include_router(memory.router)

    return app
