"""Voice loop state machine.

The loop progresses through a small set of named states. Every transition
publishes a `voice.state_changed` event to the broker, so the desktop app
(and the orb visualization) can render presence in real time.
"""

from __future__ import annotations

from enum import StrEnum


class VoiceState(StrEnum):
    """Coarse-grained states the desktop app cares about.

    Finer-grained subphases (e.g. partial transcription progress) are surfaced
    via separate event types, not by adding states here.
    """

    IDLE = "idle"
    """Waiting for the wake word. Orb breathing softly."""

    WAKING = "waking"
    """Wake word fired; capturing the lead-in audio. Orb glows briefly."""

    LISTENING = "listening"
    """Capturing user speech, gated by VAD. Orb pulses cool-blue at peaks."""

    TRANSCRIBING = "transcribing"
    """Speech ended; STT + emotion classifier running. Orb shimmers neutral."""

    THINKING = "thinking"
    """Agent is producing a response. Orb swirls internally."""

    SPEAKING = "speaking"
    """TTS chunks streaming back to speakers. Orb pulses warm gold."""

    ERROR = "error"
    """Recoverable error — the loop will return to IDLE next tick."""


# Transitions allowed in the loop. Any other transition is a bug.
_LEGAL: dict[VoiceState, frozenset[VoiceState]] = {
    VoiceState.IDLE: frozenset({VoiceState.WAKING, VoiceState.ERROR}),
    VoiceState.WAKING: frozenset({VoiceState.LISTENING, VoiceState.IDLE, VoiceState.ERROR}),
    VoiceState.LISTENING: frozenset({VoiceState.TRANSCRIBING, VoiceState.IDLE, VoiceState.ERROR}),
    VoiceState.TRANSCRIBING: frozenset({VoiceState.THINKING, VoiceState.IDLE, VoiceState.ERROR}),
    VoiceState.THINKING: frozenset({VoiceState.SPEAKING, VoiceState.IDLE, VoiceState.ERROR}),
    # SPEAKING → WAKING is the follow-up window: after a reply, the loop
    # listens for continued conversation without requiring the wake word.
    VoiceState.SPEAKING: frozenset({VoiceState.WAKING, VoiceState.IDLE, VoiceState.ERROR}),
    VoiceState.ERROR: frozenset({VoiceState.IDLE}),
}


def is_legal_transition(from_state: VoiceState, to_state: VoiceState) -> bool:
    if from_state == to_state:
        return True  # idempotent re-entries are fine
    return to_state in _LEGAL[from_state]
