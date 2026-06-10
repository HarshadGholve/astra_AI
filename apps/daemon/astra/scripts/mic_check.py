"""Microphone + VAD diagnostic.

Answers "why doesn't Astra hear me" with numbers instead of guesses:

    uv run astra-mic-check

It lists input devices, records six seconds (talk normally through it!),
reports mic level percentiles, runs Silero VAD over the capture, and ends
with a verdict: the threshold/gain settings that would make this mic work.
"""

from __future__ import annotations

import asyncio
import sys

from astra.config import get_settings
from astra.observability import configure_logging
from astra.voice.audio import DEFAULT_FRAME_SAMPLES, Frame

_CAPTURE_SECONDS = 6


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(len(ordered) * pct / 100), len(ordered) - 1)
    return ordered[index]


async def _run() -> int:
    settings = get_settings()
    configure_logging(level="warning", json=False)

    try:
        import sounddevice as sd  # noqa: PLC0415
    except (ImportError, OSError):
        print("sounddevice unavailable — `uv sync --extra voice` and install libportaudio2.")
        return 1

    print("\nSmart Astra — mic check")
    print("\nInput devices (* = default):")
    default_input = sd.default.device[0]
    for index, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            marker = "*" if index == default_input else " "
            print(f"  {marker} [{index}] {dev['name']}")

    device = settings.voice_input_device or None
    gain = settings.voice_mic_gain
    print(f"\nUsing device: {device or 'default'}   gain: {gain}x")
    print(f"Recording {_CAPTURE_SECONDS} s — SPEAK NORMALLY, a full sentence or two...\n")

    recording = sd.rec(
        int(_CAPTURE_SECONDS * 16_000),
        samplerate=16_000,
        channels=1,
        dtype="int16",
        device=device,
    )
    sd.wait()

    import numpy as np  # noqa: PLC0415

    samples = recording.reshape(-1).astype(np.float32) * gain
    samples = np.clip(samples, -32768, 32767).astype(np.int16)

    # ---- Level analysis ----------------------------------------------------
    frame_rms: list[float] = []
    for start in range(0, samples.size - DEFAULT_FRAME_SAMPLES, DEFAULT_FRAME_SAMPLES):
        window = samples[start : start + DEFAULT_FRAME_SAMPLES].astype(np.float32)
        frame_rms.append(float(np.sqrt(np.mean(window**2)) / 32768.0))

    loud = _percentile(frame_rms, 95)
    floor = _percentile(frame_rms, 20)
    print(f"  level   p95 RMS {loud:.4f}   noise floor {floor:.4f}")

    # ---- VAD analysis ------------------------------------------------------
    try:
        from astra.voice.adapters.vad_silero import SileroVAD  # noqa: PLC0415

        vad = SileroVAD(threshold=settings.voice_vad_threshold)
    except Exception as exc:
        print(f"  vad     unavailable ({exc}) — level analysis only")
        return 1

    probs: list[float] = []
    pcm = samples.tobytes()
    frame_bytes = DEFAULT_FRAME_SAMPLES * 2
    for start in range(0, len(pcm) - frame_bytes, frame_bytes):
        decision = await vad.feed(Frame(samples=pcm[start : start + frame_bytes]))
        if decision.confidence > 0:
            probs.append(decision.confidence)

    max_prob = max(probs, default=0.0)
    speech_frames = sum(1 for p in probs if p >= settings.voice_vad_threshold)
    print(
        f"  vad     max prob {max_prob:.2f}   "
        f"frames ≥ threshold({settings.voice_vad_threshold}): {speech_frames}/{len(probs)}"
    )

    _verdict(
        speech_frames=speech_frames,
        max_prob=max_prob,
        loud=loud,
    )
    return 0


def _verdict(*, speech_frames: int, max_prob: float, loud: float) -> None:
    print("\nVerdict:")
    if speech_frames >= 10:
        print("  ✓ This mic + settings work. If the demo still misses you,")
        print("    speak within ~4 s of the chime.")
    elif max_prob >= 0.25:
        suggested = round(max(0.15, max_prob * 0.7), 2)
        print(f"  ✗ VAD almost fires (max {max_prob:.2f}) but misses the threshold.")
        print(f"    Set ASTRA_VOICE_VAD_THRESHOLD={suggested} in .env")
    elif loud >= 0.01:
        print("  ✗ Audible signal but VAD doesn't read it as speech.")
        print("    Try ASTRA_VOICE_MIC_GAIN=3 in .env, and re-run this check.")
    else:
        print("  ✗ Barely any signal from this mic.")
        print("    Check OS input volume / mute, or pick another device above")
        print("    via ASTRA_VOICE_INPUT_DEVICE=<index>. Then re-run this check.")


def main() -> None:
    sys.exit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
