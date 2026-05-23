"""Typed payloads for voice-loop events.

Every event is a plain TypedDict so it serialises to JSON over the WebSocket
without further mapping. The `type` field is the source of truth on the wire;
the class names are just for editor support.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class StateChangedEvent(TypedDict):
    type: Literal["voice.state_changed"]
    state: str  # VoiceState value
    previous: str


# ---------------------------------------------------------------------------
# Wake
# ---------------------------------------------------------------------------


class WakeDetectedEvent(TypedDict):
    type: Literal["voice.wake_detected"]
    word: str
    confidence: float


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


class PartialTranscriptEvent(TypedDict):
    type: Literal["voice.partial_transcript"]
    text: str


class EmotionPayload(TypedDict):
    label: str  # neutral | happy | sad | angry | tired | excited | …
    valence: float  # -1..1
    arousal: float  # 0..1
    pitch: NotRequired[float]
    energy: NotRequired[float]
    speech_rate: NotRequired[float]


class FinalTranscriptEvent(TypedDict):
    type: Literal["voice.final_transcript"]
    text: str
    duration_ms: int
    emotion: EmotionPayload


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class AgentTokenEvent(TypedDict):
    type: Literal["agent.token"]
    text: str
    done: bool


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


class TTSChunkEvent(TypedDict):
    """One chunk of synthesised audio for the desktop app's playback meter.

    The actual PCM bytes are *not* shipped to the desktop — playback happens
    daemon-side via the AudioSink. This event carries only metadata so the UI
    can drive the orb's speaking animation in sync with audio.
    """

    type: Literal["voice.tts_chunk"]
    sequence: int
    duration_ms: int
    final: bool


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VoiceErrorEvent(TypedDict):
    type: Literal["voice.error"]
    stage: str  # wake | vad | stt | emotion | tts | loop
    message: str
