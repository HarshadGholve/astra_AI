"""Voice adapter tests.

Each test mocks the underlying ML library so we exercise the wrapper's
buffering, conversion, and protocol conformance without needing a real
model file or microphone. End-to-end verification against real hardware
is the `astra-voice-demo` script, run by the user.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from astra.voice.audio import Frame

# ---------------------------------------------------------------------------
# Heuristic emotion — no mocking needed; it's pure numpy.
# ---------------------------------------------------------------------------


def _have(module: str) -> bool:
    """True if an optional dep is importable."""
    try:
        __import__(module)
    except ImportError:
        return False
    else:
        return True


pytestmark = pytest.mark.skipif(not _have("numpy"), reason="voice extra not installed")


async def test_heuristic_emotion_silence_is_neutral_or_tired() -> None:
    from astra.voice.adapters.emotion_heuristic import HeuristicEmotion  # noqa: PLC0415

    e = HeuristicEmotion()
    payload = await e.classify(b"\x00\x00" * 16_000, sample_rate=16_000)
    assert payload["label"] in {"neutral", "tired"}
    assert payload["arousal"] == pytest.approx(0.0, abs=0.05)


async def test_heuristic_emotion_loud_signal_lifts_arousal() -> None:
    import numpy as np  # noqa: PLC0415

    from astra.voice.adapters.emotion_heuristic import HeuristicEmotion  # noqa: PLC0415

    # ~0.5 amplitude white noise (random tonal-ish content).
    rng = np.random.default_rng(seed=42)
    samples = (rng.standard_normal(16_000) * 0.5 * 32767).astype(np.int16)
    payload = await HeuristicEmotion().classify(samples.tobytes(), sample_rate=16_000)
    assert payload["arousal"] > 0.5
    assert payload["label"] != "neutral"


# ---------------------------------------------------------------------------
# Silero VAD — patch onnxruntime.InferenceSession + huggingface_hub.
# ---------------------------------------------------------------------------


def _make_silero_session(prob: float) -> Any:
    session = MagicMock()
    import numpy as np  # noqa: PLC0415

    # Returns (prob, new_state)
    session.run.return_value = [
        np.array([[prob]], dtype=np.float32),
        np.zeros((2, 1, 128), dtype=np.float32),
    ]
    return session


async def test_silero_vad_buffers_then_runs_inference() -> None:
    pytest.importorskip("onnxruntime")
    from pathlib import Path  # noqa: PLC0415

    with (
        patch(
            "astra.voice.adapters.vad_silero._fetch_model",
            return_value=Path("/tmp/silero_vad.onnx"),
        ),
        patch(
            "onnxruntime.InferenceSession",
            return_value=_make_silero_session(prob=0.92),
        ),
    ):
        from astra.voice.adapters.vad_silero import SileroVAD  # noqa: PLC0415

        vad = SileroVAD(threshold=0.5)
        # One 30 ms frame (480 samples) is less than the model's 512-sample
        # chunk — VAD should return non-speech without invoking the model.
        small = Frame(samples=b"\x00\x00" * 480)
        d = await vad.feed(small)
        assert d.is_speech is False
        assert d.confidence == 0.0
        # Second frame pushes us past the chunk threshold.
        d2 = await vad.feed(small)
        assert d2.is_speech is True
        assert d2.confidence == pytest.approx(0.92)


# ---------------------------------------------------------------------------
# openWakeWord — patch the Model class.
# ---------------------------------------------------------------------------


async def test_openwakeword_emits_detection_above_threshold() -> None:
    pytest.importorskip("openwakeword")

    engine = MagicMock()
    engine.predict.return_value = {"hey_jarvis": 0.81}
    engine.reset = MagicMock()

    with (
        patch("openwakeword.utils.download_models"),
        patch("openwakeword.model.Model", return_value=engine),
    ):
        from astra.voice.adapters.wake_openwakeword import (  # noqa: PLC0415
            OpenWakeWordDetector,
        )

        wake = OpenWakeWordDetector(model="hey_jarvis", threshold=0.5)

    # Need 1280 samples (80 ms) of audio to trigger inference. One 30 ms
    # frame is 480 samples, so 3 frames -> 1440 samples (enough to flush
    # one chunk plus leftover).
    frame = Frame(samples=b"\x00\x40" * 480)  # non-zero so callbacks fire
    det = None
    for _ in range(3):
        det = await wake.feed(frame)
        if det is not None:
            break
    assert det is not None
    assert det.word == "hey_jarvis"
    assert det.confidence == pytest.approx(0.81)


async def test_openwakeword_respects_cooldown() -> None:
    pytest.importorskip("openwakeword")

    engine = MagicMock()
    engine.predict.return_value = {"hey_jarvis": 0.9}
    engine.reset = MagicMock()

    with (
        patch("openwakeword.utils.download_models"),
        patch("openwakeword.model.Model", return_value=engine),
    ):
        from astra.voice.adapters.wake_openwakeword import (  # noqa: PLC0415
            OpenWakeWordDetector,
        )

        wake = OpenWakeWordDetector(threshold=0.5, cooldown_chunks=5)

    frame = Frame(samples=b"\x00\x40" * 480)

    # First detection after enough buffer.
    first: Any = None
    for _ in range(3):
        first = await wake.feed(frame)
        if first is not None:
            break
    assert first is not None

    # Subsequent feeds while in cooldown must not detect again.
    seen = 0
    for _ in range(8):
        d = await wake.feed(frame)
        if d is not None:
            seen += 1
    # After the cooldown expires we should see at most one more fire — and
    # importantly not five.
    assert seen <= 1


# ---------------------------------------------------------------------------
# faster-whisper STT — patch WhisperModel.
# ---------------------------------------------------------------------------


async def test_whisper_stt_returns_text_from_segments() -> None:
    pytest.importorskip("faster_whisper")

    seg1 = MagicMock(text=" hello")
    seg2 = MagicMock(text=" there ")
    engine = MagicMock()
    engine.transcribe.return_value = ([seg1, seg2], MagicMock())

    with patch("faster_whisper.WhisperModel", return_value=engine):
        from astra.voice.adapters.stt_whisper import WhisperSTT  # noqa: PLC0415

        stt = WhisperSTT(model="distil-small.en", compute_type="int8")

    # One second of silence — 32000 bytes of int16.
    transcript = await stt.transcribe(b"\x00\x00" * 16_000, sample_rate=16_000)
    assert transcript.text == "hello there"
    assert transcript.duration_ms == 1000
    assert transcript.is_final is True


# ---------------------------------------------------------------------------
# Supertonic TTS — patch the SDK class.
# ---------------------------------------------------------------------------


async def test_supertonic_tts_chunks_audio_and_resamples() -> None:
    pytest.importorskip("supertonic")
    import numpy as np  # noqa: PLC0415

    # SDK returns (wav_44.1k_float32, duration). Make a 200 ms tone.
    wav = np.zeros(44_100 // 5, dtype=np.float32)
    duration = np.array([wav.size / 44_100], dtype=np.float32)
    sdk = MagicMock()
    sdk.synthesize.return_value = (wav, duration)
    sdk.get_voice_style.return_value = MagicMock(name="F1-Style")

    with patch("supertonic.TTS", return_value=sdk):
        from astra.voice.adapters.tts_supertonic import SupertonicTTS  # noqa: PLC0415
        from astra.voice.stages import SpeakingStyle  # noqa: PLC0415

        tts = SupertonicTTS(model="supertonic-3", voice_name="F1")
        chunks = [c async for c in tts.synthesize("hi", style=SpeakingStyle())]

    assert len(chunks) > 0
    assert all(c.sample_rate == 16_000 for c in chunks)
    assert chunks[-1].final is True
    # Total resampled samples should be ~200ms at 16kHz = 3200 samples.
    total_samples = sum(len(c.samples) // 2 for c in chunks)
    assert 2_900 <= total_samples <= 3_500
    # Sequences are monotonic from 1.
    assert [c.sequence for c in chunks] == list(range(1, len(chunks) + 1))


async def test_supertonic_skips_empty_text() -> None:
    pytest.importorskip("supertonic")
    sdk = MagicMock()
    sdk.get_voice_style.return_value = MagicMock()

    with patch("supertonic.TTS", return_value=sdk):
        from astra.voice.adapters.tts_supertonic import SupertonicTTS  # noqa: PLC0415
        from astra.voice.stages import SpeakingStyle  # noqa: PLC0415

        tts = SupertonicTTS()
        chunks = [c async for c in tts.synthesize("   ", style=SpeakingStyle())]

    assert chunks == []
    sdk.synthesize.assert_not_called()
