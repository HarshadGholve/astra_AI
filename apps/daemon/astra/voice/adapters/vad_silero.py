"""Silero VAD v5 adapter (ONNX direct, no PyTorch dep).

The Silero VAD model is a small stateful network: each call consumes a
fixed-size audio chunk and the LSTM hidden state, returns a speech
probability and the next state. We download the ~2 MB ONNX file from
the project's GitHub repo on first use, cache it under the daemon's
data dir, and feed state back ourselves.

Why ONNX direct: the `silero-vad` pip package pulls torch + torchaudio
(~2 GB) as transitive deps; we want the voice extra to stay lean.

Model expects 16 kHz mono. We accept 30 ms frames from the loop and
buffer up to the model's native chunk size (512 samples = 32 ms) before
running inference. In practice frames and chunks line up closely enough
that latency stays under one frame's worth.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from astra.config import get_settings
from astra.observability.logging import get_logger
from astra.voice.audio import Frame
from astra.voice.stages import VADDecision

if TYPE_CHECKING:
    import numpy.typing as npt

_log = get_logger(__name__)

# Silero VAD v5 ONNX — chunk size in samples at 16 kHz. The model input is
# the chunk PREPENDED with the last 64 samples of the previous chunk
# ("context"), i.e. 576 samples total. Feeding a bare 512 yields ~0.0
# probabilities for everything — silently. Ask me how I know.
_CHUNK_SAMPLES = 512
_CONTEXT_SAMPLES = 64

_MODEL_URL = (
    "https://github.com/snakers4/silero-vad/raw/refs/heads/master"
    "/src/silero_vad/data/silero_vad.onnx"
)
_MODEL_FILENAME = "silero_vad.onnx"


def _fetch_model(cache_dir: str | None) -> Path:
    """Download silero_vad.onnx into the daemon's cache, idempotent."""
    if cache_dir is None:
        cache_dir = str(get_settings().data_dir / "models" / "silero-vad")
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    model_path = cache_path / _MODEL_FILENAME
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    _log.info("vad.silero_downloading", url=_MODEL_URL, target=str(model_path))
    urllib.request.urlretrieve(_MODEL_URL, model_path)
    return model_path


class SileroVAD:
    """Implements the `VAD` protocol with start/keep hysteresis.

    Real-world mic audio (laptop mics, distance, room tone) produces lower
    probabilities than clean studio speech, and probs dip mid-word. Two
    thresholds fix both failure modes: speech *starts* at `threshold` and
    *stays alive* down to `keep_threshold`, so a marginal mic doesn't get
    its sentences chopped at every consonant.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.4,
        keep_threshold: float | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.threshold = threshold
        self.keep_threshold = keep_threshold if keep_threshold is not None else threshold * 0.6
        self._speaking = False
        self._cache_dir = cache_dir
        self._session: Any = None
        self._np: Any = None
        # LSTM hidden state — 2 layers, batch 1, 128 features, float32.
        self._state: npt.NDArray[Any] | None = None
        # Trailing 64 samples of the previous chunk, prepended to the next.
        self._context: npt.NDArray[Any] | None = None
        self._sr_array: npt.NDArray[Any] | None = None
        self._buffer: bytearray = bytearray()
        self._sample_rate: int = 16_000
        self._load()

    def _load(self) -> None:
        try:
            import numpy as np  # noqa: PLC0415
            import onnxruntime as ort  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "Silero VAD requires the `voice` extra (`uv sync --extra voice`)."
            ) from exc

        path = _fetch_model(self._cache_dir)
        # Single-threaded session: VAD inference is sub-ms so threading
        # overhead actively hurts.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self._np = np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)
        self._sr_array = np.array(self._sample_rate, dtype=np.int64)
        _log.info("vad.silero_loaded", model=str(path), threshold=self.threshold)

    async def feed(self, frame: Frame) -> VADDecision:
        np = self._np
        assert np is not None and self._session is not None
        if frame.sample_rate != self._sample_rate:
            # Reject unexpected rates loudly rather than emit garbage.
            raise ValueError(f"Silero VAD expects {self._sample_rate} Hz, got {frame.sample_rate}")

        # Buffer until we have one model chunk worth of audio.
        self._buffer.extend(frame.samples)
        chunk_bytes = _CHUNK_SAMPLES * 2  # int16
        if len(self._buffer) < chunk_bytes:
            # Not enough yet — repeat the current speaking state rather than
            # injecting a spurious "silence" frame mid-word.
            return VADDecision(is_speech=self._speaking, confidence=0.0)

        chunk_int16 = np.frombuffer(bytes(self._buffer[:chunk_bytes]), dtype=np.int16)
        del self._buffer[:chunk_bytes]
        # Normalise to float32 in [-1, 1].
        chunk = chunk_int16.astype(np.float32) / 32768.0
        chunk = chunk.reshape(1, -1)
        # v5 input = [context | chunk] (576 samples at 16 kHz).
        model_input = np.concatenate([self._context, chunk], axis=1)

        prob_out, new_state = self._session.run(
            None,
            {"input": model_input, "state": self._state, "sr": self._sr_array},
        )
        self._state = new_state
        self._context = chunk[:, -_CONTEXT_SAMPLES:]
        prob = float(prob_out.item())
        # Hysteresis: easier to stay speaking than to start.
        active = self.keep_threshold if self._speaking else self.threshold
        self._speaking = prob >= active
        return VADDecision(is_speech=self._speaking, confidence=prob)

    async def reset(self) -> None:
        if self._np is None:
            return
        self._state = self._np.zeros((2, 1, 128), dtype=self._np.float32)
        self._context = self._np.zeros((1, _CONTEXT_SAMPLES), dtype=self._np.float32)
        self._buffer.clear()
        self._speaking = False
