"""Construct a VoiceLoop from settings.

Phase 1a builds an all-synthetic loop: SilentSource (no microphone) + null
stages. The loop runs, but it does no real speech recognition or synthesis
— its purpose for now is to prove the architecture, exercise event flow,
and give the desktop app a real channel to subscribe to.

Phase 1b will conditionally swap in real adapters here based on settings
flags and dependency availability.
"""

from __future__ import annotations

from astra.agent.echo import EchoAgent
from astra.config import get_settings
from astra.observability.logging import get_logger
from astra.voice.audio import NullSink, SilentSource
from astra.voice.loop import VoiceLoop, VoiceLoopConfig
from astra.voice.stages import (
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    ScriptedSTT,
    SilentTTS,
)

_log = get_logger(__name__)


def build_voice_loop() -> VoiceLoop:
    """Wire a VoiceLoop using current settings + synthetic stages."""
    settings = get_settings()

    config = VoiceLoopConfig(
        silence_timeout_ms=settings.voice_silence_timeout_ms,
        wake_grace_ms=settings.voice_wake_grace_ms,
        max_utterance_ms=settings.voice_max_utterance_ms,
    )

    loop = VoiceLoop(
        source=SilentSource(realtime=True),
        sink=NullSink(),
        wake=ManualWake(word=settings.voice_wake_word),
        vad=EnergyVAD(),
        stt=ScriptedSTT(text="[phase-1a stub transcript]"),
        emotion=NeutralEmotion(),
        agent=EchoAgent(),
        tts=SilentTTS(),
        config=config,
    )

    _log.info(
        "voice.built",
        mode="phase-1a",
        wake_word=settings.voice_wake_word,
        source="silent",
        sink="null",
        note="real adapters arrive in Phase 1b",
    )
    return loop
