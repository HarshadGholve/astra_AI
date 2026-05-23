"""FastAPI app factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from astra import __version__
from astra.api.routes import health, ws
from astra.config import get_settings
from astra.observability import configure_logging, get_logger, init_tracing


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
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
    )
    try:
        yield
    finally:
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

    return app
