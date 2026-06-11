"""VoiceLoop — the always-on orchestrator.

Pulls frames from an `AudioSource`, advances a state machine, dispatches work
to the wake / VAD / STT / emotion / agent / TTS stages, plays synthesised
audio through an `AudioSink`, and publishes every transition to the broker.

Built against the protocols in `stages.py` — every stage is replaceable.
Tests construct a loop with all-synthetic stages and a `ScriptedSource`;
production constructs it with real adapters in Phase 1b.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections import deque
from dataclasses import dataclass

from astra.api.events import Broker, get_broker
from astra.observability.logging import get_logger
from astra.voice.audio import AudioSink, AudioSource, Frame, NullSink, SilentSource
from astra.voice.events import (
    AgentTokenEvent,
    EmotionPayload,
    FinalTranscriptEvent,
    PartialTranscriptEvent,
    StateChangedEvent,
    TTSChunkEvent,
    VoiceErrorEvent,
    WakeDetectedEvent,
)
from astra.voice.stages import (
    STT,
    TTS,
    VAD,
    Agent,
    AgentInput,
    Emotion,
    EnergyVAD,
    ManualWake,
    NeutralEmotion,
    ScriptedSTT,
    SilentTTS,
    SpeakingStyle,
    WakeWord,
)
from astra.voice.state import VoiceState, is_legal_transition

_log = get_logger(__name__)


@dataclass(slots=True)
class VoiceLoopConfig:
    """Knobs that control the loop's behavior without changing the stages."""

    # How long of silence after speech onset before we close the utterance.
    silence_timeout_ms: int = 800
    # Max utterance length — hard cap to keep memory bounded.
    max_utterance_ms: int = 30_000
    # After wake-word fires, we wait this long for the user to start talking
    # before returning to IDLE. Field testing showed 2.5 s is too tight —
    # people need a beat to realise the assistant heard them.
    wake_grace_ms: int = 4_000
    # After Astra finishes speaking, keep listening this long for a reply —
    # continued conversation must not require the wake word every turn.
    # 0 disables (always return to IDLE after speaking).
    follow_up_ms: int = 6_000
    # Number of recent user turns the echo agent gets as history.
    history_limit: int = 8
    # Play a short chime when the wake word fires, so the user knows the
    # assistant is listening. Without it people talk into dead air or wait
    # for an acknowledgment that never comes.
    wake_chime: bool = True
    # Frames of audio kept while WAKING and prepended to the utterance when
    # speech starts. VAD takes 2-3 chunks to confirm speech, and without
    # this pre-roll the first syllable gets clipped ("hello" -> "ello").
    prebuffer_frames: int = 12


def _style_for(emotion: EmotionPayload) -> SpeakingStyle:
    """Tone-matched delivery (plan §3.3): meet the user where they are.

    Tired/sad → slower and warmer; excited/happy → a touch more energy.
    TTS engines apply what they support (Supertonic: pace; Orpheus reads
    emotion from the text itself); richer mapping arrives with Sesame CSM.
    """
    label = emotion.get("label", "neutral")
    if label in ("tired", "sad"):
        return SpeakingStyle(warmth=0.8, energy=0.3, pace=0.92, pause_strategy="thoughtful")
    if label in ("excited", "happy"):
        return SpeakingStyle(warmth=0.6, energy=0.8, pace=1.08)
    if label == "angry":
        return SpeakingStyle(warmth=0.7, energy=0.4, pace=0.96, pause_strategy="thoughtful")
    return SpeakingStyle()


def _make_chime(sample_rate: int) -> bytes:
    """A soft two-tone rising chime, ~200 ms, int16 mono."""
    out = bytearray()
    for freq, dur_ms in ((660.0, 90), (990.0, 110)):
        n = sample_rate * dur_ms // 1000
        for i in range(n):
            env = min(1.0, i / (n * 0.15)) * (1.0 - i / n)
            val = int(0.22 * env * 32767 * math.sin(2 * math.pi * freq * i / sample_rate))
            out += val.to_bytes(2, "little", signed=True)
    return bytes(out)


class VoiceLoop:
    """One-shot wake → listen → think → speak cycle, run forever."""

    def __init__(
        self,
        *,
        source: AudioSource | None = None,
        sink: AudioSink | None = None,
        wake: WakeWord | None = None,
        vad: VAD | None = None,
        stt: STT | None = None,
        emotion: Emotion | None = None,
        agent: Agent,
        tts: TTS | None = None,
        broker: Broker | None = None,
        config: VoiceLoopConfig | None = None,
    ) -> None:
        self.source: AudioSource = source or SilentSource()
        self.sink: AudioSink = sink or NullSink()
        self.wake: WakeWord = wake or ManualWake()
        self.vad: VAD = vad or EnergyVAD()
        self.stt: STT = stt or ScriptedSTT(text="hello")
        self.emotion: Emotion = emotion or NeutralEmotion()
        self.agent = agent
        self.tts: TTS = tts or SilentTTS()
        self.broker = broker or get_broker()
        self.config = config or VoiceLoopConfig()

        self._state: VoiceState = VoiceState.IDLE
        self._utterance: bytearray = bytearray()
        # All "time" in the loop is *audio time* — frames accumulated since
        # the user's turn began. In production audio comes in at real time
        # so audio-ms ≈ wall-clock-ms; in tests this lets us drive synthetic
        # sources faster than realtime without skewing the timing logic.
        self._turn_audio_ms: int = 0
        self._silence_run_ms: int = 0
        self._history: list[str] = []
        self._task: asyncio.Task[None] | None = None
        self._stop_requested = False
        self._prebuffer: deque[bytes] = deque(maxlen=self.config.prebuffer_frames)
        self._chime = _make_chime(self.sink.sample_rate) if self.config.wake_chime else b""
        self._waking_max_vad: float = 0.0
        # WAKING serves two roles with different timeouts: post-wake grace
        # and the post-reply follow-up window.
        self._grace_ms: int = self.config.wake_grace_ms
        self._paused = False

    # ------------------------------------------------------------------ public

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def paused(self) -> bool:
        return self._paused

    async def set_paused(self, paused: bool) -> None:
        """Mute / unmute her ears.

        Pausing while she's waiting for or capturing speech abandons that
        turn immediately; if she's already processing or answering, the
        turn finishes — interrupting mid-reply is barge-in, a different
        feature.
        """
        if paused == self._paused:
            return
        self._paused = paused
        if paused and self._state in (VoiceState.WAKING, VoiceState.LISTENING):
            self._utterance.clear()
            self._prebuffer.clear()
            await self._transition(VoiceState.IDLE)
        await self.broker.publish({"type": "voice.paused", "paused": paused})
        _log.info("voice.paused" if paused else "voice.resumed")

    async def start(self) -> None:
        if self._task is not None:
            return
        await self.source.start()
        await self.sink.start()
        self._stop_requested = False
        self._task = asyncio.create_task(self._run(), name="voice-loop")

    async def stop(self) -> None:
        self._stop_requested = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self.source.stop()
        await self.sink.stop()

    # ------------------------------------------------------------------ loop

    async def _run(self) -> None:
        try:
            async for frame in self.source.frames():
                if self._stop_requested:
                    break
                await self._process_frame(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _log.exception("voice.loop_crashed", exc_info=exc)
            await self._publish_error("loop", str(exc))

    async def _process_frame(self, frame: Frame) -> None:
        if self._state == VoiceState.IDLE:
            if self._paused:
                return  # ears off — consume the frame, hear nothing
            det = await self.wake.feed(frame)
            if det is not None:
                await self._publish_wake(det.word, det.confidence)
                await self._begin_listen_window(self.config.wake_grace_ms)
                if self._chime:
                    await self.sink.play(self._chime)
            return

        # All non-IDLE states advance the turn clock by one frame.
        self._turn_audio_ms += frame.frame_ms

        if self._state == VoiceState.WAKING:
            self._prebuffer.append(frame.samples)
            decision = await self.vad.feed(frame)
            self._waking_max_vad = max(self._waking_max_vad, decision.confidence)
            if decision.is_speech:
                # Seed the utterance with the pre-roll so the first syllable
                # (spoken while VAD was still deciding) isn't clipped.
                for samples in self._prebuffer:
                    self._utterance.extend(samples)
                self._prebuffer.clear()
                await self._transition(VoiceState.LISTENING)
                self._silence_run_ms = 0
            elif self._turn_audio_ms >= self._grace_ms:
                # The single most useful number for diagnosing "it doesn't
                # hear me": how close VAD got to its start threshold.
                _log.warning(
                    "voice.wake_timeout",
                    max_vad_prob=round(self._waking_max_vad, 3),
                    grace_ms=self._grace_ms,
                )
                await self.broker.publish(
                    {
                        "type": "voice.wake_timeout",
                        "max_vad_prob": round(self._waking_max_vad, 3),
                        "grace_ms": self._grace_ms,
                    }
                )
                await self._transition(VoiceState.IDLE)
            return

        if self._state == VoiceState.LISTENING:
            decision = await self.vad.feed(frame)
            self._utterance.extend(frame.samples)
            if decision.is_speech:
                self._silence_run_ms = 0
            else:
                self._silence_run_ms += frame.frame_ms

            ended = (
                self._silence_run_ms >= self.config.silence_timeout_ms
                or self._turn_audio_ms >= self.config.max_utterance_ms
            )
            if ended:
                await self._handle_utterance_end()
            return

    async def _handle_utterance_end(self) -> None:
        await self._transition(VoiceState.TRANSCRIBING)
        audio = bytes(self._utterance)
        self._utterance.clear()

        try:
            # STT + emotion run concurrently — same audio, two analysers.
            transcript_task = asyncio.create_task(
                self.stt.transcribe(audio, sample_rate=self.source.sample_rate)
            )
            emotion_task = asyncio.create_task(
                self.emotion.classify(audio, sample_rate=self.source.sample_rate)
            )
            transcript, emotion = await asyncio.gather(transcript_task, emotion_task)
        except Exception as exc:
            _log.exception("voice.stt_failed", exc_info=exc)
            await self._publish_error("stt", str(exc))
            await self._transition(VoiceState.IDLE)
            return

        await self.broker.publish(
            PartialTranscriptEvent(type="voice.partial_transcript", text=transcript.text)
        )
        await self.broker.publish(
            FinalTranscriptEvent(
                type="voice.final_transcript",
                text=transcript.text,
                duration_ms=transcript.duration_ms,
                emotion=emotion,
            )
        )

        await self._transition(VoiceState.THINKING)
        turn = AgentInput(
            text=transcript.text,
            emotion=emotion,
            history=list(self._history),
        )

        reply_tokens: list[str] = []
        try:
            async for token in self.agent.respond(turn):
                reply_tokens.append(token)
                await self.broker.publish(
                    AgentTokenEvent(type="agent.token", text=token, done=False)
                )
        except Exception as exc:
            _log.exception("voice.agent_failed", exc_info=exc)
            await self._publish_error("agent", str(exc))
            await self._transition(VoiceState.IDLE)
            return

        reply = "".join(reply_tokens)
        await self.broker.publish(AgentTokenEvent(type="agent.token", text="", done=True))

        # Remember both sides of the exchange for the history window.
        self._history.append(f"user: {transcript.text}")
        self._history.append(f"astra: {reply}")
        self._history = self._history[-self.config.history_limit * 2 :]

        await self._speak(reply, style=_style_for(emotion))

        if self.config.follow_up_ms > 0 and not self._paused:
            # Keep the conversation open: discard the audio captured while
            # we were thinking/speaking (it contains Astra's own voice),
            # then listen for a reply — no wake word needed.
            await self.source.drain()
            await self._begin_listen_window(self.config.follow_up_ms)
        else:
            await self._transition(VoiceState.IDLE)

    async def _begin_listen_window(self, grace_ms: int) -> None:
        """Enter WAKING: fresh turn state, VAD reset, speech-or-timeout."""
        await self._transition(VoiceState.WAKING)
        self._utterance.clear()
        self._prebuffer.clear()
        self._turn_audio_ms = 0
        self._silence_run_ms = 0
        self._waking_max_vad = 0.0
        self._grace_ms = grace_ms
        # Fresh VAD state per window — the last turn's LSTM tail shouldn't
        # color this one's endpointing.
        await self.vad.reset()

    async def _speak(self, text: str, *, style: SpeakingStyle) -> None:
        await self._transition(VoiceState.SPEAKING)
        try:
            async for chunk in self.tts.synthesize(text, style=style):
                await self.sink.play(chunk.samples)
                await self.broker.publish(
                    TTSChunkEvent(
                        type="voice.tts_chunk",
                        sequence=chunk.sequence,
                        duration_ms=chunk.duration_ms,
                        final=chunk.final,
                    )
                )
            await self.sink.flush()
        except Exception as exc:
            _log.exception("voice.tts_failed", exc_info=exc)
            await self._publish_error("tts", str(exc))

    # --------------------------------------------------------------- helpers

    async def _transition(self, to_state: VoiceState) -> None:
        if not is_legal_transition(self._state, to_state):
            _log.warning(
                "voice.illegal_transition",
                from_state=self._state.value,
                to_state=to_state.value,
            )
        previous = self._state
        self._state = to_state
        await self.broker.publish(
            StateChangedEvent(
                type="voice.state_changed",
                state=to_state.value,
                previous=previous.value,
            )
        )

    async def _publish_wake(self, word: str, confidence: float) -> None:
        await self.broker.publish(
            WakeDetectedEvent(type="voice.wake_detected", word=word, confidence=confidence)
        )

    async def _publish_error(self, stage: str, message: str) -> None:
        await self.broker.publish(VoiceErrorEvent(type="voice.error", stage=stage, message=message))
