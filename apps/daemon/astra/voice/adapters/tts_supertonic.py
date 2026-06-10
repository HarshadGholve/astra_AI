"""Supertonic TTS adapter.

Wraps the official `supertonic` Python SDK. Supertonic-3 downloads
automatically on first instantiation (~100 MB). Output comes back as one
float32 numpy array at 44.1 kHz; we resample down to 16 kHz and chunk
into 30 ms pieces so the loop streams playback through the broker /
sink under the same backpressure characteristics as a streaming TTS.

For Phase 1c, when Sesame CSM lands, the chunking + resampling logic
moves into a small `TTSRouter` shared by both.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from typing import Any

from astra.observability.logging import get_logger
from astra.voice.audio import DEFAULT_SAMPLE_RATE
from astra.voice.stages import SpeakingStyle, TTSChunk

_log = get_logger(__name__)

_NATIVE_RATE = 44_100
_OUTPUT_RATE = DEFAULT_SAMPLE_RATE  # 16 kHz — what the rest of the loop uses
_CHUNK_MS = 30

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+")


def _split_sentences(text: str) -> list[str]:
    """Split for streamed synthesis; glue tiny fragments ("Yes.") forward."""
    raw = [s.strip() for s in _SENTENCE_BOUNDARY.split(text.strip()) if s.strip()]
    merged: list[str] = []
    for sentence in raw:
        if merged and len(merged[-1]) <= 10:
            merged[-1] = f"{merged[-1]} {sentence}"
        else:
            merged.append(sentence)
    return merged or [text.strip()]


class SupertonicTTS:
    """Implements the `TTS` protocol via Supertonic's SDK."""

    def __init__(
        self,
        *,
        model: str = "supertonic-3",
        voice_name: str = "F1",
        total_steps: int = 8,
        sample_rate: int = _OUTPUT_RATE,
    ) -> None:
        self.model_name = model
        self.voice_name = voice_name
        self.total_steps = total_steps
        self.sample_rate = sample_rate
        self._tts: Any = None
        self._style: Any = None
        self._np: Any = None
        self._resample_poly: Any = None
        self._load()

    def _load(self) -> None:
        try:
            import numpy as np  # noqa: PLC0415
            from scipy.signal import resample_poly  # noqa: PLC0415
            from supertonic import TTS  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "Supertonic requires the `voice` extra (`uv sync --extra voice`)."
            ) from exc

        _log.info("tts.supertonic_loading", model=self.model_name)
        self._tts = TTS(model=self.model_name, auto_download=True)
        self._style = self._tts.get_voice_style(voice_name=self.voice_name)
        self._np = np
        self._resample_poly = resample_poly
        _log.info(
            "tts.supertonic_loaded",
            model=self.model_name,
            voice=self.voice_name,
        )

    async def synthesize(self, text: str, *, style: SpeakingStyle) -> AsyncIterator[TTSChunk]:
        if not text.strip():
            return
        assert self._tts is not None and self._np is not None

        # Map SpeakingStyle.pace → Supertonic's speed multiplier (1.05 is
        # their tuned default). Warmth / energy / pause_strategy currently
        # have no direct Supertonic knob — they'll matter when Sesame CSM
        # lands in Phase 1c.
        speed = max(0.6, min(1.6, 1.05 * style.pace))

        # Sentence-streamed: synthesize one sentence at a time so playback
        # starts after the first sentence, not after the whole reply. On
        # this class of CPU that cuts time-to-first-audio by ~Nx for an
        # N-sentence reply.
        sentences = _split_sentences(text)
        seq = 0
        for index, sentence in enumerate(sentences):
            pcm = await asyncio.to_thread(self._synth_one, sentence, speed)
            last_sentence = index == len(sentences) - 1

            chunk_samples = self.sample_rate * _CHUNK_MS // 1000
            total = int(pcm.size)
            for start in range(0, total, chunk_samples):
                end = min(start + chunk_samples, total)
                seq += 1
                yield TTSChunk(
                    sequence=seq,
                    samples=pcm[start:end].tobytes(),
                    sample_rate=self.sample_rate,
                    final=last_sentence and end >= total,
                )
                # Yield to the loop so events stream in real time.
                await asyncio.sleep(0)

    def _synth_one(self, sentence: str, speed: float) -> Any:
        """Blocking: synthesize one sentence → 1-D int16 at self.sample_rate."""
        assert self._tts is not None and self._np is not None
        np = self._np

        wav, _duration = self._tts.synthesize(
            text=sentence,
            voice_style=self._style,
            total_steps=self.total_steps,
            speed=speed,
            silence_duration=0.15,
        )

        # The SDK returns shape (1, N). Flatten BEFORE resampling —
        # resample_poly's default axis is 0, and resampling the batch axis
        # of a (1, N) array silently does nothing to the audio. The field
        # symptom: 44.1 kHz audio played at 16 kHz, i.e. demonic noises.
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if self.sample_rate != _NATIVE_RATE:
            wav = self._resample_poly(wav, self.sample_rate, _NATIVE_RATE)

        wav = np.clip(wav, -1.0, 1.0)
        return (wav * 32767.0).astype(np.int16)
