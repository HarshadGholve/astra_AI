"""Follow-up conversation — continued turns without re-waking."""

from __future__ import annotations

import asyncio
from typing import Any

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
from astra.voice.state import VoiceState, is_legal_transition

SILENT_FRAME = Frame(samples=b"\x00\x00" * 480)
LOUD_FRAME = Frame(samples=b"\x00\x40" * 480)


def _two_turn_source() -> ScriptedSource:
    """Speech, silence (ends turn 1), speech again, silence (ends turn 2)."""
    frames = (
        [SILENT_FRAME] * 3  # wake grace lead-in
        + [LOUD_FRAME] * 10  # turn 1 speech
        + [SILENT_FRAME] * 8  # ends turn 1 (silence_timeout 120ms = 4 frames)
        + [LOUD_FRAME] * 10  # turn 2 speech — arrives during follow-up
        + [SILENT_FRAME] * 30  # ends turn 2, then follow-up times out
    )
    return ScriptedSource(frames)


async def _collect_until_idle_after(
    broker: Broker, loop: VoiceLoop, wake: ManualWake, *, n_transcripts: int
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        transcripts = 0
        try:
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=2.0)
                except TimeoutError:
                    break
                events.append(event)
                if event.get("type") == "voice.final_transcript":
                    transcripts += 1
                if (
                    transcripts >= n_transcripts
                    and event.get("type") == "voice.state_changed"
                    and event["state"] == "idle"
                ):
                    break
        finally:
            await loop.stop()
    return events


async def test_two_turns_from_one_wake() -> None:
    broker = Broker()
    wake = ManualWake()
    loop = VoiceLoop(
        source=_two_turn_source(),
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        stt=ScriptedSTT(text="hello again"),
        emotion=NeutralEmotion(),
        agent=EchoAgent(token_delay_ms=0),
        tts=SilentTTS(ms_per_word=30),
        broker=broker,
        config=VoiceLoopConfig(
            silence_timeout_ms=120,
            wake_grace_ms=10_000,
            follow_up_ms=10_000,  # generous — script controls timing
        ),
    )

    events = await _collect_until_idle_after(broker, loop, wake, n_transcripts=2)

    transcripts = [e for e in events if e.get("type") == "voice.final_transcript"]
    wakes = [e for e in events if e.get("type") == "voice.wake_detected"]
    assert len(transcripts) == 2  # two full turns...
    assert len(wakes) == 1  # ...from a single wake word

    # After speaking, the loop went back to WAKING (follow-up), not IDLE.
    states = [e["state"] for e in events if e.get("type") == "voice.state_changed"]
    speak_index = states.index("speaking")
    assert states[speak_index + 1] == "waking"


async def test_follow_up_times_out_to_idle() -> None:
    broker = Broker()
    wake = ManualWake()
    source = ScriptedSource(
        [SILENT_FRAME] * 3 + [LOUD_FRAME] * 10 + [SILENT_FRAME] * 40  # one turn, then quiet
    )
    loop = VoiceLoop(
        source=source,
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        stt=ScriptedSTT(text="hi"),
        emotion=NeutralEmotion(),
        agent=EchoAgent(token_delay_ms=0),
        tts=SilentTTS(ms_per_word=30),
        broker=broker,
        config=VoiceLoopConfig(
            silence_timeout_ms=120,
            wake_grace_ms=10_000,
            follow_up_ms=300,  # 10 silent frames end the follow-up window
        ),
    )

    events = await _collect_until_idle_after(broker, loop, wake, n_transcripts=1)

    transcripts = [e for e in events if e.get("type") == "voice.final_transcript"]
    assert len(transcripts) == 1
    states = [e["state"] for e in events if e.get("type") == "voice.state_changed"]
    # speaking → waking (follow-up) → idle (timed out).
    speak_index = states.index("speaking")
    assert states[speak_index + 1 :][:2] == ["waking", "idle"]


async def test_follow_up_disabled_returns_to_idle() -> None:
    broker = Broker()
    wake = ManualWake()
    source = ScriptedSource([SILENT_FRAME] * 3 + [LOUD_FRAME] * 10 + [SILENT_FRAME] * 10)
    loop = VoiceLoop(
        source=source,
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        stt=ScriptedSTT(text="hi"),
        emotion=NeutralEmotion(),
        agent=EchoAgent(token_delay_ms=0),
        tts=SilentTTS(ms_per_word=30),
        broker=broker,
        config=VoiceLoopConfig(silence_timeout_ms=120, wake_grace_ms=10_000, follow_up_ms=0),
    )

    events = await _collect_until_idle_after(broker, loop, wake, n_transcripts=1)
    states = [e["state"] for e in events if e.get("type") == "voice.state_changed"]
    speak_index = states.index("speaking")
    assert states[speak_index + 1] == "idle"


def test_speaking_to_waking_is_legal() -> None:
    assert is_legal_transition(VoiceState.SPEAKING, VoiceState.WAKING)


async def test_mic_drain_empties_queue() -> None:
    from astra.voice.devices import MicrophoneSource  # noqa: PLC0415

    mic = MicrophoneSource(queue_max=8)
    mic._loop = asyncio.get_running_loop()
    for i in range(5):
        mic._enqueue(bytes([i]) * 4)
    assert mic._queue.qsize() == 5
    await mic.drain()
    assert mic._queue.qsize() == 0
