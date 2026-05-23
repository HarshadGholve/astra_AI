"""Heuristic emotion classifier.

A small, deliberately humble first pass at the "tone-aware" pillar. It
extracts three signals from the raw int16 audio and maps them to a label
plus valence / arousal scores:

  - **energy** (RMS) — drives arousal
  - **pitch** (autocorrelation peak) — distinguishes up/down inflection
  - **rate** (zero-crossing density) — distinguishes calm from rapid speech

It will *not* match emotion2vec on subtle prosody. It will catch the
obvious cases — calm, tired, energetic, excited — which is enough for the
echo agent's tone branches to feel real until Phase 1c lands a real model.

Pure-Python with numpy; no model files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from astra.observability.logging import get_logger
from astra.voice.events import EmotionPayload

if TYPE_CHECKING:
    pass

_log = get_logger(__name__)


class HeuristicEmotion:
    """Implements the `Emotion` protocol via signal-processing heuristics."""

    def __init__(self) -> None:
        self._np: Any = None
        try:
            import numpy as np  # noqa: PLC0415

            self._np = np
        except ImportError as exc:
            raise RuntimeError(
                "Heuristic emotion needs numpy from the `voice` extra (`uv sync --extra voice`)."
            ) from exc

    async def classify(self, audio: bytes, *, sample_rate: int) -> EmotionPayload:
        np = self._np
        assert np is not None
        if not audio:
            return EmotionPayload(label="neutral", valence=0.0, arousal=0.0)

        pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size == 0:
            return EmotionPayload(label="neutral", valence=0.0, arousal=0.0)

        # ---- Energy (RMS) -> arousal ------------------------------------
        rms = float(np.sqrt(np.mean(pcm**2)))

        # ---- Zero-crossing rate -> speech rate proxy --------------------
        # ZCR scales with both high-frequency content and rate of articulation.
        signs = np.sign(pcm)
        zcr = float(np.mean(np.abs(signs[1:] - signs[:-1]) > 0))

        # ---- Pitch estimate (very coarse autocorrelation) ---------------
        # Look in the human pitch range 80-400 Hz.
        min_lag = sample_rate // 400
        max_lag = sample_rate // 80
        if pcm.size > max_lag * 2:
            window = pcm[: max_lag * 2]
            autocorr = np.correlate(window, window, mode="full")
            autocorr = autocorr[autocorr.size // 2 :]
            search = autocorr[min_lag:max_lag]
            peak = int(search.argmax()) + min_lag
            pitch = float(sample_rate / max(peak, 1))
        else:
            pitch = 0.0

        # ---- Map to {label, valence, arousal} ---------------------------
        # Arousal sits on rms (clamped); valence borrows from pitch + zcr.
        arousal = float(min(1.0, rms * 8.0))  # rms ~0.125 → arousal 1.0
        valence = 0.0
        label = "neutral"

        if arousal < 0.15:
            label = "tired"
            valence = -0.3
        elif arousal > 0.55 and zcr > 0.08:
            label = "excited"
            valence = 0.6
        elif arousal > 0.35:
            label = "happy" if pitch > 180 else "calm"
            valence = 0.3 if label == "happy" else 0.1
        elif zcr > 0.12:
            # High ZCR with moderate energy can signal tension.
            label = "angry"
            valence = -0.5

        return EmotionPayload(
            label=label,
            valence=float(valence),
            arousal=arousal,
            pitch=pitch,
            energy=rms,
            speech_rate=zcr,
        )
