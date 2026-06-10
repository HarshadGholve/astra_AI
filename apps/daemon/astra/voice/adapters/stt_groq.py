"""Groq-hosted Whisper STT.

whisper-large-v3-turbo on Groq transcribes a few seconds of audio in a few
hundred milliseconds — on a no-GPU laptop that's an order of magnitude
faster than local faster-whisper. Free-tier limits (7.2K audio-seconds per
hour) are far beyond personal-assistant usage.

Audio stays local otherwise; only the spoken utterance reaches Groq, the
same provider already seeing the conversation text. Users who want
fully-local STT set ASTRA_VOICE_STT_BACKEND=local.
"""

from __future__ import annotations

import io
import wave
from collections.abc import AsyncIterator

import httpx

from astra.observability.logging import get_logger
from astra.voice.stages import Transcript

_log = get_logger(__name__)

_TIMEOUT = httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)


def _pcm_to_wav(audio: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)  # int16
        wav.setframerate(sample_rate)
        wav.writeframes(audio)
    return buffer.getvalue()


class GroqWhisperSTT:
    """Implements the `STT` protocol against Groq's transcription API."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = "whisper-large-v3-turbo",
        language: str | None = "en",
    ) -> None:
        self.model = model
        self.language = language
        self._url = f"{base_url.rstrip('/')}/audio/transcriptions"
        self._client = httpx.AsyncClient(
            timeout=_TIMEOUT,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        _log.info("stt.groq_ready", model=model)

    async def transcribe(self, audio: bytes, *, sample_rate: int) -> Transcript:
        duration_ms = (len(audio) // 2) * 1000 // sample_rate

        data: dict[str, str] = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language

        response = await self._client.post(
            self._url,
            data=data,
            files={"file": ("utterance.wav", _pcm_to_wav(audio, sample_rate), "audio/wav")},
        )
        response.raise_for_status()
        text = str(response.json().get("text", "")).strip()
        return Transcript(text=text, duration_ms=duration_ms, is_final=True)

    async def partials(self, audio: bytes, *, sample_rate: int) -> AsyncIterator[Transcript]:
        yield await self.transcribe(audio, sample_rate=sample_rate)

    async def aclose(self) -> None:
        await self._client.aclose()
