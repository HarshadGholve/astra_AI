"""Health and readiness endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from astra import __version__
from astra.config import get_settings

router = APIRouter()


@router.get("/health", tags=["meta"])
async def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "env": settings.env,
        "persona": settings.persona_name,
    }


@router.get("/readiness", tags=["meta"])
async def readiness() -> dict[str, Any]:
    """Phase 0 stub. Phase 3+ will probe Qdrant, SQLite, Ollama, etc."""
    return {"ready": True, "checks": {}}
