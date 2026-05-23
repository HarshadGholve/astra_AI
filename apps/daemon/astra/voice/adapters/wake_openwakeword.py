"""openWakeWord adapter.

Stock models ship with the package. The plan starts with `hey_jarvis` —
training a custom `hey_astra` model (~50 voice samples) lands in Phase 8.

openWakeWord wants 16 kHz mono int16 audio in 80 ms chunks; our loop hands
us 30 ms frames, so we buffer up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from astra.observability.logging import get_logger
from astra.voice.audio import Frame
from astra.voice.stages import WakeDetection

if TYPE_CHECKING:
    import numpy as np  # noqa: F401

_log = get_logger(__name__)

# openWakeWord chunk size at 16 kHz.
_WAKE_CHUNK_SAMPLES = 1280  # 80 ms


class OpenWakeWordDetector:
    """Implements the `WakeWord` protocol."""

    def __init__(
        self,
        *,
        model: str = "hey_jarvis",
        threshold: float = 0.5,
        cooldown_chunks: int = 25,  # ~2 s between detections
    ) -> None:
        self.model_name = model
        self.threshold = threshold
        self._cooldown_chunks = cooldown_chunks
        self._cooldown_remaining = 0
        self._engine: Any = None
        self._np: Any = None
        self._buffer: bytearray = bytearray()
        self._load()

    def _load(self) -> None:
        try:
            import numpy as np  # noqa: PLC0415
            from openwakeword.model import Model  # noqa: PLC0415
            from openwakeword.utils import download_models  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "openWakeWord requires the `voice` extra (`uv sync --extra voice`)."
            ) from exc

        # The package ships without model weights; this fetches the named
        # stock model on first use. No-op if already cached.
        download_models(model_names=[self.model_name])

        self._engine = Model(
            wakeword_models=[self.model_name],
            inference_framework="onnx",
        )
        self._np = np
        _log.info(
            "wake.openwakeword_loaded",
            model=self.model_name,
            threshold=self.threshold,
        )

    async def feed(self, frame: Frame) -> WakeDetection | None:
        if frame.sample_rate != 16_000:
            raise ValueError(f"openWakeWord expects 16 kHz, got {frame.sample_rate}")

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        self._buffer.extend(frame.samples)
        chunk_bytes = _WAKE_CHUNK_SAMPLES * 2
        if len(self._buffer) < chunk_bytes:
            return None

        np = self._np
        assert np is not None and self._engine is not None
        chunk = np.frombuffer(bytes(self._buffer[:chunk_bytes]), dtype=np.int16)
        del self._buffer[:chunk_bytes]

        predictions = self._engine.predict(chunk)
        # predict() returns {model_name: probability}
        for name, prob in predictions.items():
            if prob >= self.threshold and self._cooldown_remaining == 0:
                self._cooldown_remaining = self._cooldown_chunks
                # Wipe the model's internal buffer so the next detection
                # isn't biased by the residual signal.
                self._engine.reset()
                return WakeDetection(word=name, confidence=float(prob))
        return None

    async def reset(self) -> None:
        if self._engine is not None:
            self._engine.reset()
        self._buffer.clear()
        self._cooldown_remaining = 0
