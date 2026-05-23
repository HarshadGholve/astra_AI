"""faster-whisper STT adapter.

Wraps faster-whisper's CTranslate2 backend. Distil-large-v3 in int8 gives
the best accent / clarity trade-off on CPU; we fall back to `distil-small.en`
when the user opts into a lighter model.

The model file (~700 MB for distil-large-v3 int8) is downloaded
automatically on first instantiation by faster-whisper itself.

Audio in: raw int16 mono PCM at 16 kHz (what the voice loop already
produces). We convert to float32 in [-1, 1] before passing to the model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from astra.observability.logging import get_logger
from astra.voice.stages import Transcript

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_log = get_logger(__name__)


class WhisperSTT:
    """Implements the `STT` protocol."""

    def __init__(
        self,
        *,
        model: str = "distil-large-v3",
        compute_type: str = "int8",
        device: str = "cpu",
        language: str | None = "en",
        beam_size: int = 1,
    ) -> None:
        self.model_name = model
        self.compute_type = compute_type
        self.device = device
        self.language = language
        self.beam_size = beam_size
        self._engine: Any = None
        self._np: Any = None
        self._load()

    def _load(self) -> None:
        try:
            import numpy as np  # noqa: PLC0415
            from faster_whisper import WhisperModel  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper requires the `voice` extra (`uv sync --extra voice`)."
            ) from exc

        _log.info(
            "stt.whisper_loading",
            model=self.model_name,
            compute_type=self.compute_type,
            device=self.device,
        )
        self._engine = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )
        self._np = np
        _log.info("stt.whisper_loaded")

    async def transcribe(self, audio: bytes, *, sample_rate: int) -> Transcript:
        if sample_rate != 16_000:
            raise ValueError(f"Whisper expects 16 kHz, got {sample_rate}")

        np = self._np
        assert np is not None and self._engine is not None

        pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        duration_ms = (len(audio) // 2) * 1000 // sample_rate

        # faster-whisper's transcribe is sync + blocking — run in thread.
        import asyncio  # noqa: PLC0415

        segments, _info = await asyncio.to_thread(
            self._engine.transcribe,
            pcm,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=False,  # we already endpointed
            condition_on_previous_text=False,  # turn-level; no carry-over
        )
        # Generator — materialise here.
        text = " ".join(seg.text.strip() for seg in segments).strip()
        confidence = 1.0  # faster-whisper doesn't expose a turn-level conf
        return Transcript(
            text=text,
            duration_ms=duration_ms,
            confidence=confidence,
            is_final=True,
        )

    async def partials(self, audio: bytes, *, sample_rate: int) -> AsyncIterator[Transcript]:
        # Phase 1b ships final-only. Streaming partials need an extra pass
        # against incremental audio chunks — useful but not required for
        # the exit criterion. Lands in Phase 2 when the agent wants live
        # transcript display in the UI.
        final = await self.transcribe(audio, sample_rate=sample_rate)
        yield final
