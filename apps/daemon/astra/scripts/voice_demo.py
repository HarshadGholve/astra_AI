"""Interactive voice-loop smoke test.

Spins up a VoiceLoop using whatever real adapters are available, subscribes
to the broker, prints state transitions / transcripts / TTS chunks to the
terminal in real time. Use this to verify the Phase 1 exit criterion:

    "Hey Astra, hello" -> spoken echo in < 1.2 s, emotion label logged.

Run after `uv sync --extra voice` and `apt install libportaudio2`:

    ASTRA_VOICE_USE_REAL_ADAPTERS=true uv run astra-voice-demo

Press Ctrl+C to stop.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time

from astra.api.events import get_broker
from astra.config import get_settings
from astra.observability import configure_logging
from astra.voice.build import build_voice_loop

# Force real adapters by default for the demo — the synthetic loop has
# nothing to demonstrate.
os.environ.setdefault("ASTRA_VOICE_USE_REAL_ADAPTERS", "true")


_EVENT_FORMATTERS = {
    "voice.state_changed": lambda e: f"  state    {e['previous']:<14}->  {e['state']}",
    "voice.wake_detected": lambda e: f"  wake     {e['word']:<14}    conf={e['confidence']:.2f}",
    "voice.partial_transcript": lambda e: f"  partial  ~ {e['text']!r}",
    "voice.final_transcript": lambda e: (
        f"  final    {e['text']!r}  ({e['duration_ms']} ms, tone={e['emotion'].get('label', '?')})"
    ),
    "agent.token": lambda e: (
        "  agent    [token done]" if e.get("done") else f"  agent    {e['text']!r}"
    ),
    "voice.tts_chunk": lambda e: (
        f"  tts      chunk {e['sequence']:>3}  {e['duration_ms']} ms"
        f"{'  (final)' if e.get('final') else ''}"
    ),
    "voice.error": lambda e: f"  error    [{e.get('stage', '?')}] {e.get('message', '')}",
    "voice.wake_timeout": lambda e: (
        f"  timeout  no speech in {e['grace_ms']} ms — max VAD prob {e['max_vad_prob']:.2f}"
        f"  (threshold not reached; try ASTRA_VOICE_VAD_THRESHOLD lower or run astra-mic-check)"
    ),
    "voice.paused": lambda e: f"  ears     {'muted' if e['paused'] else 'listening again'}",
    "research.started": lambda e: (
        f"  research {e['question']!r}\n           queries: {', '.join(e['queries'])}"
    ),
    "research.source_found": lambda e: f"  source   {e['title'][:60]}  ({e['url']})",
    "research.page_read": lambda e: f"  read     {e['url']}  ({e['chars']} chars)",
}


async def _print_events(stop: asyncio.Event) -> None:
    broker = get_broker()
    async with broker.subscribe() as q:
        while not stop.is_set():
            try:
                event = await asyncio.wait_for(q.get(), timeout=0.5)
            except TimeoutError:
                continue
            fmt = _EVENT_FORMATTERS.get(event["type"])
            line = fmt(event) if fmt else f"  {event['type']}  {event}"
            print(line, flush=True)


async def _run() -> int:
    settings = get_settings()
    configure_logging(level=settings.log_level, json=False)

    print("\nSmart Astra — voice demo")
    print(f"  wake model: {settings.voice_wake_model} (threshold {settings.voice_wake_threshold})")
    print(f"  real adapters: {settings.voice_use_real_adapters}")
    print("  Ctrl+C to stop.\n")

    # Same brain + memory selection as the daemon — ConversationAgent when
    # Groq / Ollama is reachable, echo otherwise. (Without this the demo
    # always echoed, which is exactly as dumb as it sounds.)
    from astra.agent import build_agent  # noqa: PLC0415 — after env defaults
    from astra.memory import build_memory  # noqa: PLC0415

    loop = build_voice_loop(agent=build_agent(memory=build_memory()))
    await loop.start()

    stop = asyncio.Event()

    def _sigint(*_args: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, _sigint)

    printer = asyncio.create_task(_print_events(stop), name="demo-printer")
    started = time.monotonic()

    try:
        while not stop.is_set():
            await asyncio.sleep(0.2)
    finally:
        elapsed = time.monotonic() - started
        await loop.stop()
        printer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await printer
        print(f"\n  stopped after {elapsed:.1f} s.")
    return 0


def main() -> None:
    sys.exit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
