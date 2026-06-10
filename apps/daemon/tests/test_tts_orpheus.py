"""Groq Orpheus TTS + the fallback chain + tone-matched delivery."""

from __future__ import annotations

import io
import wave
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from astra.voice.stages import SpeakingStyle, TTSChunk

pytestmark = pytest.mark.skipif(
    not pytest.importorskip("numpy", reason="voice extra not installed"),
    reason="voice extra not installed",
)

SPEECH_URL = "https://api.groq.test/v1/audio/speech"


def _wav_bytes(*, seconds: float = 0.2, rate: int = 24_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x10" * int(rate * seconds))
    return buffer.getvalue()


@respx.mock
async def test_orpheus_synthesizes_resamples_and_chunks() -> None:
    from astra.voice.adapters.tts_orpheus import GroqOrpheusTTS  # noqa: PLC0415

    respx.post(SPEECH_URL).mock(
        return_value=httpx.Response(200, content=_wav_bytes(seconds=0.2, rate=24_000))
    )
    tts = GroqOrpheusTTS(api_key="gk", base_url="https://api.groq.test/v1")
    chunks = [c async for c in tts.synthesize("hello there", style=SpeakingStyle())]
    await tts.aclose()

    assert chunks
    assert all(c.sample_rate == 16_000 for c in chunks)
    assert chunks[-1].final is True
    # 200 ms at 16 kHz = 3200 samples after resampling from 24 kHz.
    total_samples = sum(len(c.samples) // 2 for c in chunks)
    assert 2_900 <= total_samples <= 3_500
    assert all(0 < c.duration_ms <= 30 for c in chunks)


@respx.mock
async def test_orpheus_skips_empty_text_without_request() -> None:
    from astra.voice.adapters.tts_orpheus import GroqOrpheusTTS  # noqa: PLC0415

    route = respx.post(SPEECH_URL).mock(return_value=httpx.Response(200, content=b""))
    tts = GroqOrpheusTTS(api_key="gk", base_url="https://api.groq.test/v1")
    chunks = [c async for c in tts.synthesize("   ", style=SpeakingStyle())]
    await tts.aclose()
    assert chunks == []
    assert route.call_count == 0


class CannedTTS:
    def __init__(self, *, fail: bool = False, label: str = "ok") -> None:
        self.fail = fail
        self.label = label
        self.calls = 0

    async def synthesize(self, text: str, *, style: SpeakingStyle) -> AsyncIterator[TTSChunk]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("rate limited (429): out of requests")
        yield TTSChunk(sequence=1, samples=b"\x01\x00" * 480, sample_rate=16_000, final=True)


async def test_fallback_uses_secondary_when_primary_fails() -> None:
    from astra.voice.adapters.tts_orpheus import FallbackTTS  # noqa: PLC0415

    primary = CannedTTS(fail=True)
    secondary = CannedTTS(label="backup")
    tts = FallbackTTS(primary=primary, secondary=secondary)

    chunks = [c async for c in tts.synthesize("hi", style=SpeakingStyle())]
    assert len(chunks) == 1
    assert primary.calls == 1
    assert secondary.calls == 1


async def test_fallback_skips_secondary_when_primary_works() -> None:
    from astra.voice.adapters.tts_orpheus import FallbackTTS  # noqa: PLC0415

    primary = CannedTTS()
    secondary = CannedTTS(label="backup")
    tts = FallbackTTS(primary=primary, secondary=secondary)

    chunks = [c async for c in tts.synthesize("hi", style=SpeakingStyle())]
    assert len(chunks) == 1
    assert secondary.calls == 0


def test_style_controller_maps_emotion_to_delivery() -> None:
    from astra.voice.events import EmotionPayload  # noqa: PLC0415
    from astra.voice.loop import _style_for  # noqa: PLC0415

    tired = _style_for(EmotionPayload(label="tired", valence=-0.3, arousal=0.1))
    assert tired.pace < 1.0
    assert tired.warmth > 0.5

    excited = _style_for(EmotionPayload(label="excited", valence=0.6, arousal=0.9))
    assert excited.pace > 1.0
    assert excited.energy > 0.5

    neutral = _style_for(EmotionPayload(label="neutral", valence=0.0, arousal=0.3))
    assert neutral == SpeakingStyle()
