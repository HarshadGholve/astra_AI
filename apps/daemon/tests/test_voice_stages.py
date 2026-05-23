"""Per-stage protocol checks + synthetic implementations."""

from __future__ import annotations

from astra.voice.audio import Frame
from astra.voice.stages import (
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    ScriptedSTT,
    SilentTTS,
    SpeakingStyle,
)


async def test_manual_wake_fires_once_then_clears() -> None:
    wake = ManualWake()
    frame = Frame(samples=b"\x00\x00" * 480)
    assert await wake.feed(frame) is None
    wake.trigger(confidence=0.9)
    det = await wake.feed(frame)
    assert det is not None
    assert det.word == "hey-astra"
    assert det.confidence == 0.9
    # Subsequent feeds should be silent again.
    assert await wake.feed(frame) is None


async def test_energy_vad_threshold() -> None:
    vad = EnergyVAD(threshold=0.1)
    silent = Frame(samples=b"\x00\x00" * 480)
    loud = Frame(samples=b"\x00\x40" * 480)  # rms ~0.5

    assert (await vad.feed(silent)).is_speech is False
    assert (await vad.feed(loud)).is_speech is True


async def test_scripted_stt_returns_configured_text() -> None:
    stt = ScriptedSTT(text="hello there")
    audio = b"\x00\x00" * 16_000  # one second
    t = await stt.transcribe(audio, sample_rate=16_000)
    assert t.text == "hello there"
    assert t.duration_ms == 1000
    assert t.is_final is True


async def test_scripted_stt_partials_progress() -> None:
    stt = ScriptedSTT(text="one two three")
    audio = b"\x00\x00" * 16_000
    partials = [p async for p in stt.partials(audio, sample_rate=16_000)]
    assert [p.text for p in partials] == ["one", "one two", "one two three"]
    assert partials[-1].is_final is True


async def test_neutral_emotion_constant() -> None:
    e = NeutralEmotion()
    payload = await e.classify(b"", sample_rate=16_000)
    assert payload["label"] == "neutral"
    assert payload["valence"] == 0.0


async def test_silent_tts_emits_metadata_correct_chunks() -> None:
    tts = SilentTTS(ms_per_word=60)
    chunks = [c async for c in tts.synthesize("two words", style=SpeakingStyle())]
    # 2 words * 60ms / 30ms per chunk = 4 chunks
    assert len(chunks) == 4
    assert [c.sequence for c in chunks] == [1, 2, 3, 4]
    assert chunks[-1].final is True
    assert chunks[0].duration_ms == 30
    assert chunks[0].sample_rate == 16_000
