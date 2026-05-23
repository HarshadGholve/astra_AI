"""Real ML adapters for the voice stages.

Each module exports an adapter class implementing one of the protocols in
`astra/voice/stages.py`. Imports are deferred to construction time so the
daemon still boots when the `voice` optional extra isn't installed.

Phase 1b adapters:
    wake_openwakeword.OpenWakeWordDetector
    vad_silero.SileroVAD
    stt_whisper.WhisperSTT
    emotion_heuristic.HeuristicEmotion
    tts_supertonic.SupertonicTTS

Phase 1c (later):
    tts_sesame.SesameCSMTTS (requires PyTorch)
    emotion_emotion2vec.Emotion2VecClassifier (richer than heuristic)
"""
