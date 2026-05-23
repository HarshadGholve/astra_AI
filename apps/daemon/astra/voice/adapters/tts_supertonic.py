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
from collections.abc import AsyncIterator
from typing import Any

from astra.observability.logging import get_logger
from astra.voice.audio import DEFAULT_SAMPLE_RATE
from astra.voice.stages import SpeakingStyle, TTSChunk

_log = get_logger(__name__)

_NATIVE_RATE = 44_100
_OUTPUT_RATE = DEFAULT_SAMPLE_RATE  # 16 kHz — what the rest of the loop uses
_CHUNK_MS = 30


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

        # Run synthesis in a thread — the SDK call is blocking.
        wav, _duration = await asyncio.to_thread(
            self._tts.synthesize,
            text=text,
            voice_style=self._style,
            total_steps=self.total_steps,
            speed=speed,
            silence_duration=0.2,
        )

        np = self._np
        # wav is float32 mono at _NATIVE_RATE. Resample if needed.
        if self.sample_rate != _NATIVE_RATE:
            wav = self._resample_poly(wav, self.sample_rate, _NATIVE_RATE)

        # Clip and convert to int16.
        wav = np.clip(wav, -1.0, 1.0)
        pcm = (wav * 32767.0).astype(np.int16)

        chunk_samples = self.sample_rate * _CHUNK_MS // 1000
        total = pcm.size
        for seq, start in enumerate(range(0, total, chunk_samples), start=1):
            end = min(start + chunk_samples, total)
            yield TTSChunk(
                sequence=seq,
                samples=pcm[start:end].tobytes(),
                sample_rate=self.sample_rate,
                final=end >= total,
            )
            # Yield to the loop so events stream in real time.
            await asyncio.sleep(0)
