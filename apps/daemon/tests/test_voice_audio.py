"""Audio types and synthetic sources/sinks."""

from __future__ import annotations

import asyncio

import pytest

from astra.voice.audio import (
    DEFAULT_FRAME_MS,
    DEFAULT_SAMPLE_RATE,
    Frame,
    NullSink,
    ScriptedSource,
    SilentSource,
)


def test_frame_size_defaults() -> None:
    samples = b"\x00\x00" * (DEFAULT_SAMPLE_RATE * DEFAULT_FRAME_MS // 1000)
    frame = Frame(samples=samples)
    assert frame.sample_rate == DEFAULT_SAMPLE_RATE
    assert frame.frame_ms == DEFAULT_FRAME_MS
    assert frame.n_samples == 480
    assert frame.rms() == pytest.approx(0.0)


def test_frame_rms_detects_signal() -> None:
    # Half-amplitude square wave: RMS should sit around 0.5.
    samples = (b"\x00\x40" * 240) + (b"\x00\xc0" * 240)  # +/-16384
    frame = Frame(samples=samples)
    assert frame.rms() == pytest.approx(0.5, rel=0.01)


async def test_silent_source_yields_zeroed_frames() -> None:
    source = SilentSource()
    await source.start()
    collected: list[Frame] = []
    async for frame in source.frames():
        collected.append(frame)
        if len(collected) >= 3:
            await source.stop()
            break
    assert len(collected) == 3
    assert all(f.rms() == 0.0 for f in collected)


async def test_scripted_source_replays_then_stops() -> None:
    fr = Frame(samples=b"\x00\x00" * 480)
    source = ScriptedSource([fr, fr])
    await source.start()
    out = [f async for f in source.frames()]
    assert len(out) == 2


async def test_null_sink_captures_writes() -> None:
    sink = NullSink()
    await sink.play(b"\x01\x00" * 100)
    await sink.play(b"\x02\x00" * 200)
    assert sink.total_samples == 300
    assert len(sink.played) == 2


def test_audio_module_smoke() -> None:
    # Just ensure importing doesn't blow up and constants are sane.
    assert DEFAULT_SAMPLE_RATE == 16_000
    assert DEFAULT_FRAME_MS == 30
    # Cleanup any lingering tasks pytest-asyncio might be tracking.
    asyncio.get_event_loop_policy()
