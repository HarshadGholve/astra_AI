"""Protocols for each stage of the voice pipeline + null/synthetic implementations.

The loop is built against these protocols. Phase 1b replaces each null
implementation with a real adapter (openWakeWord, Silero VAD, faster-whisper,
emotion2vec, Sesame CSM, Supertonic) without touching the loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from astra.voice.audio import DEFAULT_SAMPLE_RATE, Frame
from astra.voice.events import EmotionPayload

# ---------------------------------------------------------------------------
# Wake word
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WakeDetection:
    word: str
    confidence: float


@runtime_checkable
class WakeWord(Protocol):
    async def feed(self, frame: Frame) -> WakeDetection | None: ...

    async def reset(self) -> None: ...


class ManualWake:
    """Wake word that fires when `trigger()` is called.

    Used in tests and as the keyboard-shortcut path for the desktop app
    (hold-to-talk). Phase 1b adds the real openWakeWord adapter alongside.
    """

    def __init__(self, *, word: str = "hey-astra") -> None:
        self.word = word
        self._pending: WakeDetection | None = None

    def trigger(self, *, confidence: float = 1.0) -> None:
        self._pending = WakeDetection(word=self.word, confidence=confidence)

    async def feed(self, _frame: Frame) -> WakeDetection | None:
        if self._pending is None:
            return None
        det, self._pending = self._pending, None
        return det

    async def reset(self) -> None:
        self._pending = None


# ---------------------------------------------------------------------------
# VAD — voice activity / endpointing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VADDecision:
    is_speech: bool
    confidence: float


@runtime_checkable
class VAD(Protocol):
    async def feed(self, frame: Frame) -> VADDecision: ...

    async def reset(self) -> None: ...


class EnergyVAD:
    """Trivial RMS-threshold VAD. Works without any ML model.

    Used as the default fallback when Silero VAD isn't installed or the user
    explicitly opts out. Phase 1b adds Silero alongside; this stays as a
    safety net.
    """

    def __init__(self, *, threshold: float = 0.02) -> None:
        self.threshold = threshold

    async def feed(self, frame: Frame) -> VADDecision:
        rms = frame.rms()
        return VADDecision(is_speech=rms >= self.threshold, confidence=rms)

    async def reset(self) -> None:
        return


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    duration_ms: int
    confidence: float = 1.0
    is_final: bool = True


@runtime_checkable
class STT(Protocol):
    async def transcribe(self, audio: bytes, *, sample_rate: int) -> Transcript: ...

    # NB: not `async def` — partials is an async-generator factory. Declaring
    # it as a regular method returning AsyncIterator matches both consumers
    # (`async for t in stt.partials(...)`) and impls that use `yield`.
    def partials(self, audio: bytes, *, sample_rate: int) -> AsyncIterator[Transcript]: ...


class ScriptedSTT:
    """Returns a configured transcript regardless of input.

    The duration is derived from the audio length so the rest of the system
    can reason about timing without pretending to do real STT.
    """

    def __init__(self, *, text: str = "hello") -> None:
        self.text = text

    async def transcribe(self, audio: bytes, *, sample_rate: int) -> Transcript:
        duration_ms = (len(audio) // 2) * 1000 // sample_rate
        return Transcript(text=self.text, duration_ms=duration_ms, is_final=True)

    async def partials(self, audio: bytes, *, sample_rate: int) -> AsyncIterator[Transcript]:
        duration_ms = (len(audio) // 2) * 1000 // sample_rate
        # Emit progressively longer prefixes for realism.
        words = self.text.split()
        for i in range(1, len(words) + 1):
            yield Transcript(
                text=" ".join(words[:i]),
                duration_ms=duration_ms * i // max(len(words), 1),
                is_final=i == len(words),
            )
            await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Emotion
# ---------------------------------------------------------------------------


@runtime_checkable
class Emotion(Protocol):
    async def classify(self, audio: bytes, *, sample_rate: int) -> EmotionPayload: ...


class NeutralEmotion:
    """Always returns a neutral reading. Cheap default."""

    async def classify(self, _audio: bytes, *, sample_rate: int) -> EmotionPayload:
        _ = sample_rate
        return EmotionPayload(
            label="neutral", valence=0.0, arousal=0.3, energy=0.0, speech_rate=1.0
        )


# ---------------------------------------------------------------------------
# Agent — the brain. Phase 1 uses an echo agent; Phase 2 swaps in LangGraph.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AgentInput:
    text: str
    emotion: EmotionPayload
    history: list[str] = field(default_factory=list)


@runtime_checkable
class Agent(Protocol):
    def respond(self, turn: AgentInput) -> AsyncIterator[str]: ...


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpeakingStyle:
    """How TTS should colour the delivery.

    Mapped from `{user emotion, intent, response sentiment}` by a controller
    in Phase 3. For Phase 1 the loop just passes a neutral style.
    """

    warmth: float = 0.5  # 0=clinical, 1=warm
    energy: float = 0.5  # 0=measured, 1=energetic
    pace: float = 1.0  # multiplier on default rate
    pause_strategy: str = "natural"  # natural | terse | thoughtful


@dataclass(frozen=True, slots=True)
class TTSChunk:
    sequence: int
    samples: bytes  # int16 PCM mono at sample_rate
    sample_rate: int
    final: bool

    @property
    def duration_ms(self) -> int:
        return (len(self.samples) // 2) * 1000 // self.sample_rate


@runtime_checkable
class TTS(Protocol):
    # Async-generator factory — see note on STT.partials.
    def synthesize(self, text: str, *, style: SpeakingStyle) -> AsyncIterator[TTSChunk]: ...


class SilentTTS:
    """Emits silence-shaped chunks. Lets tests verify timing and event flow.

    Produces roughly 60 ms of "speech" per word, in 30 ms chunks. The orb
    will still pulse correctly because chunk metadata is real.
    """

    def __init__(self, *, sample_rate: int = DEFAULT_SAMPLE_RATE, ms_per_word: int = 60) -> None:
        self.sample_rate = sample_rate
        self.ms_per_word = ms_per_word
        self.chunk_ms = 30

    async def synthesize(self, text: str, *, style: SpeakingStyle) -> AsyncIterator[TTSChunk]:
        _ = style
        word_count = max(len(text.split()), 1)
        total_ms = word_count * self.ms_per_word
        chunk_samples = self.sample_rate * self.chunk_ms // 1000
        chunk_bytes = b"\x00\x00" * chunk_samples

        produced_ms = 0
        seq = 0
        while produced_ms < total_ms:
            produced_ms += self.chunk_ms
            seq += 1
            yield TTSChunk(
                sequence=seq,
                samples=chunk_bytes,
                sample_rate=self.sample_rate,
                final=produced_ms >= total_ms,
            )
            await asyncio.sleep(0)
