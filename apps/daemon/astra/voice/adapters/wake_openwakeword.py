"""openWakeWord adapter.

Stock models ship with the package (`hey_jarvis`, `alexa`, `hey_mycroft`…).
There is NO stock "hey_astra" — a custom model needs a training run
(Phase 8). Until then, asking for an unknown name falls back to
`hey_jarvis` with a loud log instead of silently killing voice wake.

Custom models are supported by passing a file path (.onnx / .tflite) as
the model setting.

Field reliability features:
- NEAR-MISS LOGGING: attempts that score below the threshold are invisible
  by default — you just feel ignored. Any window peaking ≥ 0.15 but under
  the threshold logs `wake.near_miss` with the score, so tuning is data,
  not guesswork.
- Optional Speex noise suppression (`pip install speexdsp-ns`) — enabled
  automatically when importable; notably improves real-room performance.

openWakeWord wants 16 kHz mono int16 audio in 80 ms chunks; our loop hands
us 30 ms frames, so we buffer up.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from astra.observability.logging import get_logger
from astra.voice.audio import Frame
from astra.voice.stages import WakeDetection

if TYPE_CHECKING:
    import numpy as np  # noqa: F401

_log = get_logger(__name__)

# openWakeWord chunk size at 16 kHz.
_WAKE_CHUNK_SAMPLES = 1280  # 80 ms

_FALLBACK_MODEL = "hey_jarvis"

# Log a near miss at most every ~3 s (per 80 ms chunk cadence).
_NEAR_MISS_FLOOR = 0.15
_NEAR_MISS_LOG_EVERY = 38


class OpenWakeWordDetector:
    """Implements the `WakeWord` protocol."""

    def __init__(
        self,
        *,
        model: str = _FALLBACK_MODEL,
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
        self._near_miss_peak = 0.0
        self._near_miss_countdown = 0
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

        speex = self._speex_available()
        framework = "onnx"
        requested = self.model_name

        if Path(requested).expanduser().is_file():
            # A custom model file (e.g. a trained hey_astra). tflite files
            # need the tflite framework; onnx files the onnx one.
            model_ref = str(Path(requested).expanduser())
            framework = "tflite" if model_ref.endswith(".tflite") else "onnx"
        else:
            import openwakeword  # noqa: PLC0415

            known = set(getattr(openwakeword, "MODELS", {}))
            if requested not in known:
                _log.warning(
                    "wake.unknown_model",
                    requested=requested,
                    using=_FALLBACK_MODEL,
                    available=sorted(known),
                    hint="no stock model by that name; a custom hey_astra "
                    "needs a training run (docs/IMPLEMENTATION_PLAN.md §4 phase 8)",
                )
                requested = _FALLBACK_MODEL
                self.model_name = _FALLBACK_MODEL
            download_models(model_names=[requested])
            model_ref = requested

        self._engine = Model(
            wakeword_models=[model_ref],
            inference_framework=framework,
            enable_speex_noise_suppression=speex,
        )
        self._np = np
        _log.info(
            "wake.openwakeword_loaded",
            model=self.model_name,
            threshold=self.threshold,
            speex_noise_suppression=speex,
        )

    @staticmethod
    def _speex_available() -> bool:
        try:
            import speexdsp_ns  # noqa: F401, PLC0415

            return True
        except ImportError:
            return False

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
                self._near_miss_peak = 0.0
                # Wipe the model's internal buffer so the next detection
                # isn't biased by the residual signal.
                self._engine.reset()
                return WakeDetection(word=name, confidence=float(prob))
            self._track_near_miss(float(prob))
        return None

    def _track_near_miss(self, prob: float) -> None:
        """Make sub-threshold attempts visible: peak score every few seconds."""
        self._near_miss_peak = max(self._near_miss_peak, prob)
        self._near_miss_countdown -= 1
        if self._near_miss_countdown <= 0:
            if self._near_miss_peak >= _NEAR_MISS_FLOOR:
                _log.info(
                    "wake.near_miss",
                    peak_score=round(self._near_miss_peak, 3),
                    threshold=self.threshold,
                    hint="heard something wake-ish below the threshold",
                )
            self._near_miss_peak = 0.0
            self._near_miss_countdown = _NEAR_MISS_LOG_EVERY

    async def reset(self) -> None:
        if self._engine is not None:
            self._engine.reset()
        self._buffer.clear()
        self._cooldown_remaining = 0
