"""Voice control endpoints.

Phase 1a: a single `POST /voice/wake` that fires the loop's ManualWake, so
the synthetic loop can be exercised without a microphone. This also doubles
as the target for the desktop app's "hold to talk" button — the same
endpoint is meaningful whether or not real wake-word detection is wired.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from astra.voice import VoiceLoop
from astra.voice.stages import ManualWake

router = APIRouter(prefix="/voice", tags=["voice"])


@router.post("/wake")
async def trigger_wake(request: Request) -> dict[str, str]:
    loop: VoiceLoop | None = getattr(request.app.state, "voice_loop", None)
    if loop is None:
        raise HTTPException(status_code=503, detail="voice loop is not running")
    if not isinstance(loop.wake, ManualWake):
        raise HTTPException(
            status_code=409,
            detail="active wake stage is not ManualWake; trigger endpoint is a no-op",
        )
    loop.wake.trigger()
    return {"status": "triggered", "wake_word": loop.wake.word}


@router.get("/state")
async def voice_state(request: Request) -> dict[str, str | bool]:
    loop: VoiceLoop | None = getattr(request.app.state, "voice_loop", None)
    if loop is None:
        return {"running": False, "state": "disabled", "paused": False}
    return {"running": True, "state": loop.state.value, "paused": loop.paused}


@router.post("/pause")
async def pause_voice(request: Request) -> dict[str, bool]:
    """Mute her ears — wake word and follow-up listening stop."""
    loop: VoiceLoop | None = getattr(request.app.state, "voice_loop", None)
    if loop is None:
        raise HTTPException(status_code=503, detail="voice loop is not running")
    await loop.set_paused(True)
    return {"paused": True}


@router.post("/resume")
async def resume_voice(request: Request) -> dict[str, bool]:
    loop: VoiceLoop | None = getattr(request.app.state, "voice_loop", None)
    if loop is None:
        raise HTTPException(status_code=503, detail="voice loop is not running")
    await loop.set_paused(False)
    return {"paused": False}
