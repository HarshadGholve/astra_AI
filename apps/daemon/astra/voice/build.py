"""Construct a VoiceLoop from settings.

The builder tries each real adapter in order and falls back to the
synthetic stage on any error. Every choice is logged so the user can see
at startup exactly which adapters are live, which are stubs, and why.

This is the single seam in the codebase that knows about both layers.
Tests construct loops directly; only the daemon's lifespan calls
`build_voice_loop()`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from astra.agent.echo import EchoAgent
from astra.config import get_settings
from astra.observability.logging import get_logger
from astra.voice.audio import AudioSink, AudioSource, NullSink, SilentSource
from astra.voice.loop import VoiceLoop, VoiceLoopConfig
from astra.voice.stages import (
    Emotion,
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    ScriptedSTT,
    SilentTTS,
)

if TYPE_CHECKING:
    from astra.voice.stages import STT, TTS, VAD, Agent, WakeWord

_log = get_logger(__name__)


def build_voice_loop(agent: Agent | None = None) -> VoiceLoop:
    """Assemble the loop. Pass `agent` to share one brain with /chat."""
    settings = get_settings()

    source: AudioSource
    sink: AudioSink
    wake: WakeWord
    vad: VAD
    stt: STT
    emotion: Emotion
    tts: TTS

    if settings.voice_use_real_adapters:
        source, sink = _build_devices(settings)
        wake = _build_wake(settings)
        vad = _build_vad(settings)
        stt = _build_stt(settings)
        emotion = _build_emotion()
        tts = _build_tts(settings)
        mode = "phase-1b"
    else:
        source = SilentSource(realtime=True)
        sink = NullSink()
        wake = ManualWake()
        vad = EnergyVAD()
        stt = ScriptedSTT(text="[synthetic — set ASTRA_VOICE_USE_REAL_ADAPTERS=true]")
        emotion = NeutralEmotion()
        tts = SilentTTS()
        mode = "phase-1a (synthetic)"

    config = VoiceLoopConfig(
        silence_timeout_ms=settings.voice_silence_timeout_ms,
        wake_grace_ms=settings.voice_wake_grace_ms,
        max_utterance_ms=settings.voice_max_utterance_ms,
        follow_up_ms=settings.voice_follow_up_ms,
    )

    loop = VoiceLoop(
        source=source,
        sink=sink,
        wake=wake,
        vad=vad,
        stt=stt,
        emotion=emotion,
        agent=agent if agent is not None else EchoAgent(),
        tts=tts,
        config=config,
    )
    _log.info(
        "voice.built",
        mode=mode,
        agent=type(loop.agent).__name__,
        wake=type(wake).__name__,
        vad=type(vad).__name__,
        stt=type(stt).__name__,
        emotion=type(emotion).__name__,
        tts=type(tts).__name__,
        source=type(source).__name__,
        sink=type(sink).__name__,
    )
    return loop


# ---------------------------------------------------------------------------
# Per-stage builders — try real, fall back to synthetic on import / load fail
# ---------------------------------------------------------------------------


def _build_devices(settings: object) -> tuple[AudioSource, AudioSink]:
    try:
        from astra.voice.devices import MicrophoneSource, SpeakerSink  # noqa: PLC0415

        source: AudioSource = MicrophoneSource(
            device=getattr(settings, "voice_input_device", None) or None,
            gain=getattr(settings, "voice_mic_gain", 1.0),
        )
        sink: AudioSink = SpeakerSink(
            device=getattr(settings, "voice_output_device", None) or None,
        )
        _log.info("voice.devices.real")
    except Exception as exc:  # broad — covers sounddevice load failure
        _log.warning("voice.devices.fallback", error=str(exc))
        source = SilentSource(realtime=True)
        sink = NullSink()
    return source, sink


def _build_wake(settings: object) -> WakeWord:
    try:
        from astra.voice.adapters.wake_openwakeword import (  # noqa: PLC0415
            OpenWakeWordDetector,
        )

        wake = OpenWakeWordDetector(
            model=getattr(settings, "voice_wake_model", "hey_jarvis"),
            threshold=getattr(settings, "voice_wake_threshold", 0.5),
        )
        _log.info("voice.wake.real")
        return wake
    except Exception as exc:
        _log.warning("voice.wake.fallback", error=str(exc))
        return ManualWake()


def _build_vad(settings: object) -> VAD:
    try:
        from astra.voice.adapters.vad_silero import SileroVAD  # noqa: PLC0415

        vad = SileroVAD(threshold=getattr(settings, "voice_vad_threshold", 0.5))
        _log.info("voice.vad.real")
        return vad
    except Exception as exc:
        _log.warning("voice.vad.fallback", error=str(exc))
        return EnergyVAD()


def _build_stt(settings: object) -> STT:
    backend = getattr(settings, "voice_stt_backend", "auto")
    groq_key = getattr(settings, "groq_api_key", None)

    # Groq Whisper: ~300 ms per utterance vs several seconds for local
    # faster-whisper on a no-GPU machine. Free tier allows 7.2K audio-sec/hr.
    if backend in ("auto", "groq") and groq_key:
        try:
            from astra.voice.adapters.stt_groq import GroqWhisperSTT  # noqa: PLC0415

            stt: STT = GroqWhisperSTT(
                api_key=groq_key,
                language=getattr(settings, "voice_stt_language", "en"),
            )
            _log.info("voice.stt.real", impl="groq-whisper-turbo")
            return stt
        except Exception as exc:
            _log.warning("voice.stt.groq_failed", error=str(exc))
    elif backend == "groq" and not groq_key:
        _log.warning("voice.stt.groq_requested_without_key", falling_back="local")

    try:
        from astra.voice.adapters.stt_whisper import WhisperSTT  # noqa: PLC0415

        local_stt: STT = WhisperSTT(
            model=getattr(settings, "voice_stt_model", "distil-large-v3"),
            compute_type=getattr(settings, "voice_stt_compute_type", "int8"),
            language=getattr(settings, "voice_stt_language", "en"),
        )
        _log.info("voice.stt.real", impl="faster-whisper-local")
        return local_stt
    except Exception as exc:
        _log.warning("voice.stt.fallback", error=str(exc))
        return ScriptedSTT(text="[stt unavailable]")


def _build_emotion() -> Emotion:
    try:
        from astra.voice.adapters.emotion_heuristic import (  # noqa: PLC0415
            HeuristicEmotion,
        )

        emotion = HeuristicEmotion()
        _log.info("voice.emotion.real", impl="heuristic")
        return emotion
    except Exception as exc:
        _log.warning("voice.emotion.fallback", error=str(exc))
        return NeutralEmotion()


def _build_tts(settings: object) -> TTS:
    local = _build_local_tts(settings)

    backend = getattr(settings, "voice_tts_backend", "auto")
    groq_key = getattr(settings, "groq_api_key", None)
    if backend in ("auto", "groq") and groq_key:
        try:
            from astra.voice.adapters.tts_orpheus import (  # noqa: PLC0415
                FallbackTTS,
                GroqOrpheusTTS,
            )

            orpheus = GroqOrpheusTTS(
                api_key=groq_key,
                model=getattr(settings, "voice_tts_groq_model", "canopylabs/orpheus-v1-english"),
                voice=getattr(settings, "voice_tts_groq_voice", "hannah"),
            )
            _log.info("voice.tts.real", impl="orpheus+fallback")
            return FallbackTTS(primary=orpheus, secondary=local)
        except Exception as exc:
            _log.warning("voice.tts.orpheus_failed", error=str(exc))

    return local


def _build_local_tts(settings: object) -> TTS:
    try:
        from astra.voice.adapters.tts_supertonic import SupertonicTTS  # noqa: PLC0415

        tts = SupertonicTTS(
            model=getattr(settings, "voice_tts_model", "supertonic-3"),
            voice_name=getattr(settings, "voice_tts_voice", "F1"),
        )
        _log.info("voice.tts.real", impl="supertonic")
        return tts
    except Exception as exc:
        _log.warning("voice.tts.fallback", error=str(exc))
        return SilentTTS()
