"""Real audio I/O via sounddevice.

`MicrophoneSource` and `SpeakerSink` are the production adapters paired
with synthetic stages in `audio.py`. They satisfy the `AudioSource` and
`AudioSink` protocols and are interchangeable with `SilentSource` /
`NullSink` in `VoiceLoop`.

System prerequisite (Debian/Ubuntu): `apt install libportaudio2`.
Module-level imports are deferred so the daemon still boots when the
`voice` extra isn't installed.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from astra.observability.logging import get_logger
from astra.voice.audio import DEFAULT_FRAME_MS, DEFAULT_SAMPLE_RATE, Frame

if TYPE_CHECKING:
    import sounddevice as sd  # noqa: F401

_log = get_logger(__name__)


class _SoundDeviceLoadError(RuntimeError):
    """Raised when sounddevice / libportaudio isn't available."""


def _require_sounddevice() -> Any:
    """Import sounddevice lazily so the daemon boots without the extra."""
    try:
        import sounddevice as sd  # noqa: PLC0415

        return sd
    except (ImportError, OSError) as exc:
        raise _SoundDeviceLoadError(
            "sounddevice unavailable — install the voice extra "
            "(`uv sync --extra voice`) and the libportaudio2 system package."
        ) from exc


# ---------------------------------------------------------------------------
# MicrophoneSource
# ---------------------------------------------------------------------------


class MicrophoneSource:
    """Streams int16 mono PCM from the default input device.

    Uses sounddevice's RawInputStream (no numpy conversion), pushes raw
    bytes into an asyncio.Queue from the audio callback thread, and yields
    Frame objects on the daemon's event loop.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        device: int | str | None = None,
        queue_max: int = 64,
        gain: float = 1.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.device = device
        # Software gain for quiet laptop mics — applied per frame with
        # clipping. 2-4x rescues marginal VAD/STT input; 1.0 is a no-op.
        self.gain = gain
        self._frame_samples = sample_rate * frame_ms // 1000
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_max)
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False

    async def start(self) -> None:
        if self._stream is not None:
            return
        sd = _require_sounddevice()
        self._loop = asyncio.get_running_loop()
        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self._frame_samples,
            dtype="int16",
            channels=1,
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()
        self._running = True
        _log.info(
            "mic.started",
            sample_rate=self.sample_rate,
            frame_ms=self.frame_ms,
            device=self.device,
        )

    async def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        _log.info("mic.stopped")

    async def frames(self) -> AsyncIterator[Frame]:
        while self._running:
            samples = await self._queue.get()
            yield Frame(
                samples=samples,
                sample_rate=self.sample_rate,
                frame_ms=self.frame_ms,
            )

    async def drain(self) -> None:
        """Dump buffered frames — mostly the assistant's own speech echo
        captured while the loop was busy thinking/speaking."""
        dropped = 0
        while not self._queue.empty():
            self._queue.get_nowait()
            dropped += 1
        if dropped:
            _log.info("mic.drained", frames=dropped)

    # ------------------------------------------------------------------ priv

    def _callback(self, indata: Any, _frames: int, _time: Any, status: Any) -> None:
        # Called by PortAudio on its own thread. Bridge to the asyncio loop.
        if status:
            _log.warning("mic.callback_status", status=str(status))
        if self._loop is None:
            return
        payload = self._apply_gain(bytes(indata))
        try:
            self._loop.call_soon_threadsafe(self._enqueue, payload)
        except RuntimeError:
            # Loop already closed during shutdown — ignore.
            return

    def _apply_gain(self, payload: bytes) -> bytes:
        if self.gain == 1.0:
            return payload
        import numpy as np  # noqa: PLC0415 — voice extra is present with sounddevice

        samples = np.frombuffer(payload, dtype=np.int16).astype(np.float32)
        boosted = np.clip(samples * self.gain, -32768.0, 32767.0)
        return boosted.astype(np.int16).tobytes()  # type: ignore[no-any-return]

    def _enqueue(self, payload: bytes) -> None:
        """Ring-buffer put: drop the oldest frame when full.

        The frame loop stalls while STT + LLM + TTS run, so the queue WILL
        fill during any reply longer than ~2 s. Dropping the oldest keeps
        the buffer fresh; raising QueueFull (the default) spams the event
        loop with exceptions and keeps stale audio instead.
        """
        if self._queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        self._queue.put_nowait(payload)


# ---------------------------------------------------------------------------
# SpeakerSink
# ---------------------------------------------------------------------------


class SpeakerSink:
    """Plays int16 mono PCM through the default output device.

    Audio is written to a RawOutputStream's ring buffer; sounddevice handles
    timing. `flush()` blocks until the buffer drains.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        device: int | str | None = None,
        block_ms: int = 20,
    ) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._block_samples = sample_rate * block_ms // 1000
        self._stream: Any = None

    async def start(self) -> None:
        if self._stream is not None:
            return
        sd = _require_sounddevice()
        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            blocksize=self._block_samples,
            dtype="int16",
            channels=1,
            device=self.device,
        )
        self._stream.start()
        _log.info("speaker.started", sample_rate=self.sample_rate, device=self.device)

    async def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        _log.info("speaker.stopped")

    async def play(self, samples: bytes) -> None:
        if self._stream is None:
            return
        # write() blocks until there's room in the ring buffer — run in a
        # thread so the event loop stays responsive.
        await asyncio.to_thread(self._stream.write, samples)

    async def flush(self) -> None:
        # write() returns once samples are in the device ring buffer, not
        # once they've left the speakers. Wait out the buffer tail so
        # follow-up listening doesn't start while Astra is still audible.
        latency = float(getattr(self._stream, "latency", 0.2) or 0.2)
        await asyncio.sleep(min(latency + 0.05, 0.5))
