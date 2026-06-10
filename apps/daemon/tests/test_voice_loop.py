"""VoiceLoop integration — all-synthetic stages, end-to-end."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from astra.agent.echo import EchoAgent
from astra.api.events import Broker
from astra.voice.audio import Frame, ScriptedSource
from astra.voice.loop import VoiceLoop, VoiceLoopConfig
from astra.voice.stages import (
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    ScriptedSTT,
    SilentTTS,
)
from astra.voice.state import VoiceState

# Frame helpers ----------------------------------------------------------------

SILENT_FRAME = Frame(samples=b"\x00\x00" * 480)
LOUD_FRAME = Frame(samples=b"\x00\x40" * 480)  # rms ~0.5


def _scripted_input(n_loud: int = 20, n_trailing_silence: int = 30) -> ScriptedSource:
    """Wake-grace silence (5 frames) + speech (n_loud) + silence (n_trailing)."""
    frames = [SILENT_FRAME] * 5 + [LOUD_FRAME] * n_loud + [SILENT_FRAME] * n_trailing_silence
    return ScriptedSource(frames)


async def _collect_events(broker: Broker, *, until_type: str) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    async with broker.subscribe() as q:
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
            except TimeoutError:
                return collected
            collected.append(event)
            if event.get("type") == until_type:
                return collected


async def _build_loop(broker: Broker, source: ScriptedSource) -> tuple[VoiceLoop, ManualWake]:
    wake = ManualWake()
    loop = VoiceLoop(
        source=source,
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        stt=ScriptedSTT(text="hello there"),
        emotion=NeutralEmotion(),
        agent=EchoAgent(token_delay_ms=0),
        tts=SilentTTS(ms_per_word=30),
        broker=broker,
        config=VoiceLoopConfig(
            silence_timeout_ms=120,  # 4 silent frames close the utterance
            wake_grace_ms=10_000,  # generous, we control timing via script
            follow_up_ms=0,  # single-turn tests; follow-up has its own file
        ),
    )
    return loop, wake


async def test_full_cycle_state_sequence() -> None:
    broker = Broker()
    loop, wake = await _build_loop(broker, _scripted_input())

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        seen_states: list[str] = []
        try:
            while VoiceState.IDLE.value not in seen_states[1:]:  # one IDLE at end
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.state_changed":
                    seen_states.append(event["state"])
                if len(seen_states) > 12:
                    break
        finally:
            await loop.stop()

    # Expected progression: WAKING → LISTENING → TRANSCRIBING → THINKING → SPEAKING → IDLE
    assert seen_states[:6] == [
        VoiceState.WAKING.value,
        VoiceState.LISTENING.value,
        VoiceState.TRANSCRIBING.value,
        VoiceState.THINKING.value,
        VoiceState.SPEAKING.value,
        VoiceState.IDLE.value,
    ]


async def test_transcript_and_emotion_published() -> None:
    broker = Broker()
    loop, wake = await _build_loop(broker, _scripted_input())

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        final: dict[str, Any] | None = None
        try:
            while final is None:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.final_transcript":
                    final = event
        finally:
            await loop.stop()

    assert final is not None
    assert final["text"] == "hello there"
    assert final["emotion"]["label"] == "neutral"
    assert final["duration_ms"] > 0


async def test_agent_tokens_then_tts_chunks() -> None:
    broker = Broker()
    loop, wake = await _build_loop(broker, _scripted_input())

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        tokens: list[str] = []
        tts_chunks: list[dict[str, Any]] = []
        saw_token_done = False
        try:
            while not (saw_token_done and tts_chunks and tts_chunks[-1].get("final")):
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "agent.token":
                    if event["done"]:
                        saw_token_done = True
                    else:
                        tokens.append(event["text"])
                elif event.get("type") == "voice.tts_chunk":
                    tts_chunks.append(event)
        finally:
            await loop.stop()

    assert "".join(tokens).startswith("You said:")
    assert len(tts_chunks) >= 1
    assert tts_chunks[-1]["final"] is True
    # Sequences are monotonic from 1.
    assert [c["sequence"] for c in tts_chunks] == list(range(1, len(tts_chunks) + 1))


async def test_wake_grace_returns_to_idle_without_speech() -> None:
    broker = Broker()
    # Source has no loud frames at all — wake fires but no speech follows.
    source = ScriptedSource([SILENT_FRAME] * 200)
    loop, wake = await _build_loop(broker, source)
    # Override config so grace expires quickly (5 frames * 30ms = 150ms > 100ms)
    loop.config.wake_grace_ms = 100

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        states: list[str] = []
        try:
            while states.count(VoiceState.IDLE.value) < 1 or VoiceState.WAKING.value not in states:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.state_changed":
                    states.append(event["state"])
                if len(states) > 6:
                    break
        finally:
            await loop.stop()

    assert states[0] == VoiceState.WAKING.value
    assert VoiceState.IDLE.value in states
    assert VoiceState.LISTENING.value not in states


async def test_audio_played_through_sink() -> None:
    from astra.voice.audio import NullSink  # noqa: PLC0415

    broker = Broker()
    sink = NullSink()
    wake = ManualWake()
    loop = VoiceLoop(
        source=_scripted_input(),
        sink=sink,
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        stt=ScriptedSTT(text="hi"),
        emotion=NeutralEmotion(),
        agent=EchoAgent(token_delay_ms=0),
        tts=SilentTTS(ms_per_word=60),
        broker=broker,
        config=VoiceLoopConfig(silence_timeout_ms=120, wake_grace_ms=10_000),
    )

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.tts_chunk" and event.get("final"):
                    break
        finally:
            await loop.stop()

    assert sink.total_samples > 0


def test_state_machine_legal_transitions() -> None:
    from astra.voice.state import is_legal_transition  # noqa: PLC0415

    # The happy path is all legal.
    assert is_legal_transition(VoiceState.IDLE, VoiceState.WAKING)
    assert is_legal_transition(VoiceState.WAKING, VoiceState.LISTENING)
    assert is_legal_transition(VoiceState.LISTENING, VoiceState.TRANSCRIBING)
    assert is_legal_transition(VoiceState.TRANSCRIBING, VoiceState.THINKING)
    assert is_legal_transition(VoiceState.THINKING, VoiceState.SPEAKING)
    assert is_legal_transition(VoiceState.SPEAKING, VoiceState.IDLE)
    # Every state can flip to ERROR or back to IDLE.
    assert is_legal_transition(VoiceState.LISTENING, VoiceState.ERROR)
    assert is_legal_transition(VoiceState.ERROR, VoiceState.IDLE)
    # Illegal jumps.
    assert not is_legal_transition(VoiceState.IDLE, VoiceState.SPEAKING)
    assert not is_legal_transition(VoiceState.SPEAKING, VoiceState.LISTENING)


@pytest.mark.parametrize(
    ("emotion_label", "expected_substring"),
    [
        ("neutral", "Got it"),
        ("tired", "pause"),
        ("happy", "energy"),
        ("angry", "breath"),
    ],
)
async def test_echo_agent_tone_branches(emotion_label: str, expected_substring: str) -> None:
    from astra.voice.events import EmotionPayload  # noqa: PLC0415
    from astra.voice.stages import AgentInput  # noqa: PLC0415

    agent = EchoAgent(token_delay_ms=0)
    payload = EmotionPayload(label=emotion_label, valence=0.0, arousal=0.5)
    turn = AgentInput(text="something", emotion=payload)
    out = "".join([t async for t in agent.respond(turn)])
    assert expected_substring in out
