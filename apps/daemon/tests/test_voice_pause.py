"""Pause / resume — her ears, switchable."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi.testclient import TestClient

from astra.agent.echo import EchoAgent
from astra.api.events import Broker
from astra.voice.audio import Frame, ScriptedSource
from astra.voice.loop import VoiceLoop, VoiceLoopConfig
from astra.voice.stages import EnergyVAD, ManualWake
from astra.voice.state import VoiceState

SILENT_FRAME = Frame(samples=b"\x00\x00" * 480)
LOUD_FRAME = Frame(samples=b"\x00\x40" * 480)


async def test_paused_loop_ignores_wake() -> None:
    broker = Broker()
    wake = ManualWake()
    loop = VoiceLoop(
        source=ScriptedSource([SILENT_FRAME] * 30),
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        agent=EchoAgent(token_delay_ms=0),
        broker=broker,
        config=VoiceLoopConfig(wake_grace_ms=10_000),
    )
    await loop.set_paused(True)

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        saw_wake = False
        try:
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=0.6)
                except TimeoutError:
                    break
                if event.get("type") == "voice.wake_detected":
                    saw_wake = True
        finally:
            await loop.stop()

    assert saw_wake is False
    assert loop.state == VoiceState.IDLE


async def test_pause_mid_listen_abandons_turn() -> None:
    broker = Broker()
    wake = ManualWake()
    loop = VoiceLoop(
        source=ScriptedSource([SILENT_FRAME] * 2 + [LOUD_FRAME] * 200),
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        agent=EchoAgent(token_delay_ms=0),
        broker=broker,
        config=VoiceLoopConfig(wake_grace_ms=10_000, silence_timeout_ms=10_000),
    )

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        try:
            # Wait until she's LISTENING, then mute.
            while True:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.state_changed" and event["state"] == "listening":
                    break
            await loop.set_paused(True)
            # The pause event and a transition back to idle must both arrive.
            saw_paused, saw_idle = False, False
            while not (saw_paused and saw_idle):
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.paused" and event.get("paused"):
                    saw_paused = True
                if event.get("type") == "voice.state_changed" and event["state"] == "idle":
                    saw_idle = True
        finally:
            await loop.stop()

    assert loop.paused is True


async def test_resume_restores_wake() -> None:
    broker = Broker()
    wake = ManualWake()
    loop = VoiceLoop(
        source=ScriptedSource([SILENT_FRAME] * 60),
        wake=wake,
        vad=EnergyVAD(threshold=0.1),
        agent=EchoAgent(token_delay_ms=0),
        broker=broker,
        config=VoiceLoopConfig(wake_grace_ms=10_000),
    )
    await loop.set_paused(True)
    await loop.set_paused(False)

    async with broker.subscribe() as q:
        wake.trigger()
        await loop.start()
        saw_wake = False
        try:
            while not saw_wake:
                event = await asyncio.wait_for(q.get(), timeout=2.0)
                if event.get("type") == "voice.wake_detected":
                    saw_wake = True
        finally:
            await loop.stop()

    assert saw_wake is True


def test_pause_routes(client: TestClient) -> None:
    # Voice is disabled in the test app — endpoints answer 503.
    assert client.post("/voice/pause").status_code == 503
    assert client.post("/voice/resume").status_code == 503
    body: dict[str, Any] = client.get("/voice/state").json()
    assert body == {"running": False, "state": "disabled", "paused": False}
