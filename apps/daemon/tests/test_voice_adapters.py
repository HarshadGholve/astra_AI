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


async def test_silero_vad_hysteresis_keeps_speech_alive() -> None:
    """Once speaking, probs above keep (0.24) but below start (0.4) sustain
    speech; below keep ends it. New speech needs the full start threshold."""
    pytest.importorskip("onnxruntime")
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    session = MagicMock()
    prob_sequence = iter([0.9, 0.3, 0.3, 0.1, 0.3])
    session.run.side_effect = lambda *_a, **_k: [
        np.array([[next(prob_sequence)]], dtype=np.float32),
        np.zeros((2, 1, 128), dtype=np.float32),
    ]

    with (
        patch(
            "astra.voice.adapters.vad_silero._fetch_model",
            return_value=Path("/tmp/silero_vad.onnx"),
        ),
        patch("onnxruntime.InferenceSession", return_value=session),
    ):
        from astra.voice.adapters.vad_silero import SileroVAD  # noqa: PLC0415

        vad = SileroVAD(threshold=0.4)  # keep = 0.24

        # Feed 512-sample frames so every feed() runs inference.
        frame = Frame(samples=b"\x00\x00" * 512)
        results = [await vad.feed(frame) for _ in range(5)]

    assert [r.is_speech for r in results] == [
        True,  # 0.9 ≥ start
        True,  # 0.3 ≥ keep while speaking
        True,  # 0.3 ≥ keep
        False,  # 0.1 < keep — speech ends
        False,  # 0.3 < start — not enough to re-enter
    ]


async def test_mic_gain_scales_and_clips() -> None:
    import numpy as np  # noqa: PLC0415

    from astra.voice.devices import MicrophoneSource  # noqa: PLC0415

    mic = MicrophoneSource(gain=3.0)
    quiet = np.array([1000, -1000, 20_000], dtype=np.int16).tobytes()
    boosted = np.frombuffer(mic._apply_gain(quiet), dtype=np.int16)
    assert list(boosted) == [3000, -3000, 32767]  # last one clipped

    passthrough = MicrophoneSource(gain=1.0)
    assert passthrough._apply_gain(quiet) == quiet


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

    # The real SDK returns shape (1, N) float32 at 44.1 kHz — 2-D. This is
    # the regression test for the field bug where resample_poly ran on the
    # batch axis and the device played 44.1 kHz audio at 16 kHz.
    wav = np.zeros((1, 44_100 // 5), dtype=np.float32)  # 200 ms tone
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
    # Sequences are monotonic from 1, and every chunk is ≤30 ms — no
    # whole-utterance mega-chunk followed by empties.
    assert [c.sequence for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(0 < c.duration_ms <= 30 for c in chunks)


async def test_supertonic_streams_per_sentence() -> None:
    pytest.importorskip("supertonic")
    import numpy as np  # noqa: PLC0415

    sdk = MagicMock()
    sdk.synthesize.return_value = (
        np.zeros((1, 44_100 // 10), dtype=np.float32),
        np.array([0.1], dtype=np.float32),
    )
    sdk.get_voice_style.return_value = MagicMock()

    with patch("supertonic.TTS", return_value=sdk):
        from astra.voice.adapters.tts_supertonic import SupertonicTTS  # noqa: PLC0415
        from astra.voice.stages import SpeakingStyle  # noqa: PLC0415

        tts = SupertonicTTS()
        chunks = [
            c
            async for c in tts.synthesize(
                "First sentence here. Second sentence too!", style=SpeakingStyle()
            )
        ]

    # One synthesize call per sentence; only the very last chunk is final.
    assert sdk.synthesize.call_count == 2
    assert sum(1 for c in chunks if c.final) == 1
    assert chunks[-1].final is True


def test_sentence_splitter_glues_short_fragments() -> None:
    pytest.importorskip("supertonic")
    from astra.voice.adapters.tts_supertonic import _split_sentences  # noqa: PLC0415

    assert _split_sentences("Hello there. How are you today?") == [
        "Hello there.",
        "How are you today?",
    ]
    # Short fragments merge forward instead of paying synth overhead alone.
    assert _split_sentences("Yes. I think we should go tomorrow morning.") == [
        "Yes. I think we should go tomorrow morning."
    ]
    assert _split_sentences("No punctuation at all") == ["No punctuation at all"]


# ---------------------------------------------------------------------------
# Groq Whisper STT — respx-mocked HTTP.
# ---------------------------------------------------------------------------


async def test_groq_stt_transcribes_wav_upload() -> None:
    import io  # noqa: PLC0415
    import wave  # noqa: PLC0415

    import httpx  # noqa: PLC0415
    import respx  # noqa: PLC0415

    from astra.voice.adapters.stt_groq import GroqWhisperSTT  # noqa: PLC0415

    captured: dict[str, bytes] = {}

    def _respond(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.content
        return httpx.Response(200, json={"text": "  hello world "})

    with respx.mock:
        respx.post("https://api.groq.test/v1/audio/transcriptions").mock(side_effect=_respond)
        stt = GroqWhisperSTT(api_key="gk", base_url="https://api.groq.test/v1")
        transcript = await stt.transcribe(b"\x00\x01" * 16_000, sample_rate=16_000)
        await stt.aclose()

    assert transcript.text == "hello world"
    assert transcript.duration_ms == 1000
    # The multipart body contains a valid WAV at the right sample rate.
    body = captured["body"]
    wav_start = body.find(b"RIFF")
    assert wav_start != -1
    with wave.open(io.BytesIO(body[wav_start:][: 44 + 32_000]), "rb") as wav:
        assert wav.getframerate() == 16_000
        assert wav.getnchannels() == 1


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
