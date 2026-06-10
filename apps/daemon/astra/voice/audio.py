"""Audio I/O types and synthetic implementations.

The whole voice loop is built against `AudioSource` and `AudioSink` protocols
— never against concrete devices. This keeps two things easy:

  1. Headless tests run the loop with `SilentSource` + `NullSink` and verify
     state transitions without any audio hardware.
  2. Phase 1b can drop in `MicrophoneSource` / `SpeakerSink` (sounddevice)
     without touching the loop itself.

All formats are PCM int16 mono. Sample rate and frame size are configurable
on the source; downstream stages assume the source enforces them.
"""

from __future__ import annotations

import array
import asyncio
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

# 16 kHz mono is what every model in our stack (openWakeWord, Silero VAD,
# Whisper) wants. We standardise on this everywhere.
DEFAULT_SAMPLE_RATE = 16_000

# 30 ms frames at 16 kHz = 480 samples. Matches Silero VAD's preferred chunk
# size and is a clean divisor for openWakeWord's 80 ms windows.
DEFAULT_FRAME_MS = 30
DEFAULT_FRAME_SAMPLES = DEFAULT_SAMPLE_RATE * DEFAULT_FRAME_MS // 1000  # 480


@dataclass(frozen=True, slots=True)
class Frame:
    """One frame of mono PCM. `samples` is little-endian int16."""

    samples: bytes
    sample_rate: int = DEFAULT_SAMPLE_RATE
    frame_ms: int = DEFAULT_FRAME_MS

    @property
    def n_samples(self) -> int:
        return len(self.samples) // 2  # int16

    def as_int16_array(self) -> array.array[int]:
        a = array.array("h")
        a.frombytes(self.samples)
        return a

    def rms(self) -> float:
        """Root-mean-square amplitude, normalised to 0..1."""
        if not self.samples:
            return 0.0
        a = self.as_int16_array()
        sq = sum(s * s for s in a) / len(a)
        return math.sqrt(sq) / 32768.0


@runtime_checkable
class AudioSource(Protocol):
    """Yields frames forever. The voice loop pulls from this."""

    sample_rate: int
    frame_ms: int

    def frames(self) -> AsyncIterator[Frame]: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def drain(self) -> None:
        """Discard any buffered/stale audio (e.g. the assistant's own
        speech echo) so the next frame the loop sees is live."""
        ...


@runtime_checkable
class AudioSink(Protocol):
    """Consumes synthesised audio chunks for playback."""

    sample_rate: int

    async def play(self, samples: bytes) -> None: ...

    async def flush(self) -> None: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


# ---------------------------------------------------------------------------
# Synthetic implementations — used by tests and the headless dev mode
# ---------------------------------------------------------------------------


class SilentSource:
    """Yields zeroed frames at real time. Useful for headless tests."""

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        realtime: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._realtime = realtime
        self._running = False
        n_samples = sample_rate * frame_ms // 1000
        self._silent_frame = Frame(
            samples=b"\x00\x00" * n_samples,
            sample_rate=sample_rate,
            frame_ms=frame_ms,
        )

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def drain(self) -> None:
        pass  # nothing buffered

    async def frames(self) -> AsyncIterator[Frame]:
        sleep_s = self.frame_ms / 1000 if self._realtime else 0
        while self._running:
            yield self._silent_frame
            if sleep_s:
                await asyncio.sleep(sleep_s)
            else:
                # Yield control so we don't starve the loop.
                await asyncio.sleep(0)


class ScriptedSource:
    """Replays a predetermined list of frames, then stops.

    For tests that need to inject a known audio sequence (e.g. wake word +
    speech + silence) and assert what the loop does with it.
    """

    def __init__(
        self,
        frames: list[Frame],
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._frames = frames
        self._running = False

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def drain(self) -> None:
        pass  # scripted frames are the test's business — never dropped

    async def frames(self) -> AsyncIterator[Frame]:
        for frame in self._frames:
            if not self._running:
                return
            yield frame
            await asyncio.sleep(0)


class NullSink:
    """Discards everything written to it. Used in tests."""

    def __init__(self, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.played: list[bytes] = []  # captured for assertions

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def play(self, samples: bytes) -> None:
        self.played.append(samples)

    async def flush(self) -> None:
        pass

    @property
    def total_samples(self) -> int:
        return sum(len(b) // 2 for b in self.played)
