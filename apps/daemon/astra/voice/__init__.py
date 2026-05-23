"""Voice loop — wake word, VAD, STT, emotion, TTS.

Phase 1a (this module): protocols, synthetic stages, state machine, VoiceLoop.
Phase 1b: real adapters for openWakeWord, Silero VAD, faster-whisper,
emotion2vec, Sesame CSM, Supertonic.
"""

from astra.voice.audio import (
    DEFAULT_FRAME_MS,
    DEFAULT_FRAME_SAMPLES,
    DEFAULT_SAMPLE_RATE,
    AudioSink,
    AudioSource,
    Frame,
    NullSink,
    ScriptedSource,
    SilentSource,
)
from astra.voice.loop import VoiceLoop, VoiceLoopConfig
from astra.voice.stages import (
    Agent,
    AgentInput,
    Emotion,
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    ScriptedSTT,
    SilentTTS,
    SpeakingStyle,
    Transcript,
    TTSChunk,
    VADDecision,
    WakeDetection,
)
from astra.voice.state import VoiceState

__all__ = [
    "DEFAULT_FRAME_MS",
    "DEFAULT_FRAME_SAMPLES",
    "DEFAULT_SAMPLE_RATE",
    "Agent",
    "AgentInput",
    "AudioSink",
    "AudioSource",
    "Emotion",
    "EnergyVAD",
    "Frame",
    "ManualWake",
    "NeutralEmotion",
    "NullSink",
    "ScriptedSTT",
    "ScriptedSource",
    "SilentSource",
    "SilentTTS",
    "SpeakingStyle",
    "TTSChunk",
    "Transcript",
    "VADDecision",
    "VoiceLoop",
    "VoiceLoopConfig",
    "VoiceState",
    "WakeDetection",
]
