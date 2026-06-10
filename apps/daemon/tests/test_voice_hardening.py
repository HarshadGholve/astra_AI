"""Voice fixes from the first field test: chime, pre-buffer, ring queue."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from astra.agent.echo import EchoAgent
from astra.api.events import Broker
from astra.voice.audio import Frame, NullSink, ScriptedSource
from astra.voice.loop import VoiceLoop, VoiceLoopConfig, _make_chime
from astra.voice.stages import (
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    SilentTTS,
    Transcript,
    VADDecision,
)

SILENT_FRAME = Frame(samples=b"\x00\x00" * 480)
LOUD_FRAME = Frame(samples=b"\x00\x40" * 480)


def test_chime_is_nonsilent_audio() -> None:
    chime = _make_chime(16_000)
    assert len(chime) > 1000
    frame = Frame(samples=chime[: 480 * 2])
    assert frame.rms() > 0.0


async def test_wake_plays_chime_through_sink() -> None:
    broker = Broker()
    sink = NullSink()
    wake = ManualWake()
    loop = VoiceLoop(
        source=ScriptedSource([SILENT_FRAME] * 10),
        sink=sink,
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        agent=EchoAgent(token_delay_ms=0),
        broker=broker,
        config=VoiceLoopConfig(wake_grace_ms=10_000),
    )
    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.state_changed" and event["state"] == "waking":
                    break
        finally:
            await loop.stop()
    # The chime (and only the chime) reached the sink.
    assert sink.total_samples > 0


async def test_chime_disabled_by_config() -> None:
    sink = NullSink()
    loop = VoiceLoop(
        source=ScriptedSource([]),
        sink=sink,
        agent=EchoAgent(token_delay_ms=0),
        config=VoiceLoopConfig(wake_chime=False),
    )
    assert loop._chime == b""


class CapturingSTT:
    """Records the audio byte-length it was asked to transcribe."""

    def __init__(self) -> None:
        self.audio_lengths: list[int] = []

    async def transcribe(self, audio: bytes, *, sample_rate: int) -> Transcript:
        self.audio_lengths.append(len(audio))
        return Transcript(text="captured", duration_ms=100)

    async def partials(self, audio: bytes, *, sample_rate: int) -> AsyncIterator[Transcript]:
        yield await self.transcribe(audio, sample_rate=sample_rate)


async def test_prebuffer_seeds_utterance_with_preroll() -> None:
    """Silent WAKING frames before speech must be included in the utterance.

    5 silent frames pass while VAD sees no speech, then 10 loud frames.
    Without the pre-buffer the utterance is 10 frames; with it, the 5
    pre-roll frames (≤ prebuffer_frames) are prepended.
    """
    broker = Broker()
    stt = CapturingSTT()
    wake = ManualWake()
    n_pre, n_loud, n_tail = 5, 10, 10
    source = ScriptedSource(
        [SILENT_FRAME] * n_pre + [LOUD_FRAME] * n_loud + [SILENT_FRAME] * n_tail
    )
    loop = VoiceLoop(
        source=source,
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        stt=stt,
        emotion=NeutralEmotion(),
        agent=EchoAgent(token_delay_ms=0),
        tts=SilentTTS(),
        broker=broker,
        config=VoiceLoopConfig(silence_timeout_ms=120, wake_grace_ms=10_000, prebuffer_frames=12),
    )
    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.final_transcript":
                    break
        finally:
            await loop.stop()

    frame_bytes = 480 * 2
    assert len(stt.audio_lengths) == 1
    captured_frames = stt.audio_lengths[0] // frame_bytes
    # Pre-roll (5) + speech (10) + trailing silence until timeout (4) = 19.
    # The point: strictly more than speech-only, including all 5 pre-roll.
    assert captured_frames >= n_pre + n_loud


async def test_vad_reset_called_on_wake() -> None:
    class ResetCountingVAD(EnergyVAD):
        def __init__(self) -> None:
            super().__init__(threshold=0.1)
            self.resets = 0

        async def reset(self) -> None:
            self.resets += 1

    broker = Broker()
    vad = ResetCountingVAD()
    wake = ManualWake()
    loop = VoiceLoop(
        source=ScriptedSource([SILENT_FRAME] * 5),
        wake=wake,
        vad=vad,
        agent=EchoAgent(token_delay_ms=0),
        broker=broker,
        config=VoiceLoopConfig(wake_grace_ms=10_000),
    )
    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.wake_detected":
                    break
        finally:
            await loop.stop()
    assert vad.resets == 1


async def test_mic_enqueue_drops_oldest_when_full() -> None:
    from astra.voice.devices import MicrophoneSource  # noqa: PLC0415

    mic = MicrophoneSource(queue_max=3)
    mic._loop = asyncio.get_running_loop()
    for i in range(5):
        mic._enqueue(bytes([i]) * 10)
    assert mic._queue.qsize() == 3
    # Oldest two were dropped — head of queue is payload #2.
    first = mic._queue.get_nowait()
    assert first[0] == 2


def test_default_wake_grace_is_4s() -> None:
    assert VoiceLoopConfig().wake_grace_ms == 4_000


async def test_wake_timeout_publishes_max_vad_diagnostic() -> None:
    """When grace expires, the loop reports how close VAD got — the number
    that turns 'it doesn't hear me' into a one-line config fix."""

    class FixedConfidenceVAD(EnergyVAD):
        async def feed(self, frame: Frame) -> VADDecision:
            decision = await super().feed(frame)
            return VADDecision(is_speech=False, confidence=max(decision.confidence, 0.31))

    broker = Broker()
    wake = ManualWake()
    loop = VoiceLoop(
        source=ScriptedSource([SILENT_FRAME] * 30),
        wake=wake,
        vad=FixedConfidenceVAD(threshold=0.9),
        agent=EchoAgent(token_delay_ms=0),
        broker=broker,
        config=VoiceLoopConfig(wake_grace_ms=300),  # 10 frames
    )
    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        timeout_event = None
        try:
            while timeout_event is None:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.wake_timeout":
                    timeout_event = event
        finally:
            await loop.stop()

    assert timeout_event["max_vad_prob"] == pytest.approx(0.31)
    assert timeout_event["grace_ms"] == 300
