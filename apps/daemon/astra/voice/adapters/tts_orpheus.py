"""Groq-hosted Orpheus TTS — the expressive voice.

Supertonic is fast but emotionally flat. Orpheus (canopylabs) on Groq's
free tier produces genuinely expressive speech. The catch: 100 requests
per day — fine for a personal assistant, but it WILL run out, which is
why the builder always wraps it in FallbackTTS with Supertonic behind it.

Response is a WAV (24 kHz mono int16); we parse with stdlib `wave`,
resample to the loop's 16 kHz, and chunk like every other TTS stage.
"""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncIterator
from typing import Any

import httpx

from astra.observability.logging import get_logger
from astra.voice.audio import DEFAULT_SAMPLE_RATE
from astra.voice.stages import TTS, SpeakingStyle, TTSChunk

_log = get_logger(__name__)

_TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
_CHUNK_MS = 30


class GroqOrpheusTTS:
    """Implements the `TTS` protocol against Groq's /audio/speech."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = "canopylabs/orpheus-v1-english",
        voice: str = "hannah",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self.model = model
        self.voice = voice
        self.sample_rate = sample_rate
        self._url = f"{base_url.rstrip('/')}/audio/speech"
        self._client = httpx.AsyncClient(
            timeout=_TIMEOUT,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        _log.info("tts.orpheus_ready", model=model, voice=voice)

    async def synthesize(self, text: str, *, style: SpeakingStyle) -> AsyncIterator[TTSChunk]:
        _ = style  # Orpheus reads emotion from the text itself
        if not text.strip():
            return

        response = await self._client.post(
            self._url,
            json={
                "model": self.model,
                "voice": self.voice,
                "input": text,
                "response_format": "wav",
            },
        )
        response.raise_for_status()
        pcm, source_rate = self._decode_wav(response.content)
        if source_rate != self.sample_rate:
            pcm = self._resample(pcm, source_rate)

        chunk_samples = self.sample_rate * _CHUNK_MS // 1000
        total = int(pcm.size)
        for seq, start in enumerate(range(0, total, chunk_samples), start=1):
            end = min(start + chunk_samples, total)
            yield TTSChunk(
                sequence=seq,
                samples=pcm[start:end].tobytes(),
                sample_rate=self.sample_rate,
                final=end >= total,
            )
            await asyncio.sleep(0)

    @staticmethod
    def _decode_wav(data: bytes) -> tuple[Any, int]:
        import numpy as np  # noqa: PLC0415

        with wave.open(io.BytesIO(data), "rb") as wav:
            rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            pcm = np.frombuffer(frames, dtype=np.int16)
            if wav.getnchannels() > 1:
                pcm = pcm.reshape(-1, wav.getnchannels()).mean(axis=1).astype(np.int16)
        return pcm, rate

    def _resample(self, pcm: Any, source_rate: int) -> Any:
        import numpy as np  # noqa: PLC0415
        from scipy.signal import resample_poly  # noqa: PLC0415

        as_float = pcm.astype(np.float32) / 32768.0
        resampled = resample_poly(as_float, self.sample_rate, source_rate)
        return (np.clip(resampled, -1.0, 1.0) * 32767.0).astype(np.int16)

    async def aclose(self) -> None:
        await self._client.aclose()


class FallbackTTS:
    """Primary TTS with automatic per-call fallback.

    Falls back only before the first chunk — a reply that started in one
    voice finishes in it. Typical trigger: Orpheus's 100/day cap (HTTP 429).
    """

    def __init__(self, primary: TTS, secondary: TTS) -> None:
        self.primary = primary
        self.secondary = secondary

    async def synthesize(self, text: str, *, style: SpeakingStyle) -> AsyncIterator[TTSChunk]:
        stream = self.primary.synthesize(text, style=style)
        try:
            first = await anext(stream)
        except StopAsyncIteration:
            return
        except Exception as exc:
            _log.warning(
                "tts.primary_failed",
                primary=type(self.primary).__name__,
                error=str(exc),
            )
            async for chunk in self.secondary.synthesize(text, style=style):
                yield chunk
            return

        yield first
        async for chunk in stream:
            yield chunk
