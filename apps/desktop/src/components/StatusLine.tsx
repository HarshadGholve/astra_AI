/** One line under the orb. Specific verbs, never "Loading…". */

import { useAstra } from "../store";
import type { VoiceState } from "../lib/types";

const STATE_WORDS: Record<VoiceState, string> = {
  idle: "",
  waking: "listening…",
  listening: "listening…",
  transcribing: "catching that…",
  thinking: "thinking…",
  speaking: "speaking…",
  error: "something hiccuped",
};

export function StatusLine() {
  const voiceState = useAstra((s) => s.voiceState);
  const statusDetail = useAstra((s) => s.statusDetail);
  const busy = useAstra((s) => s.busy);
  const paused = useAstra((s) => s.paused);

  const working = statusDetail || STATE_WORDS[voiceState] || (busy ? "thinking…" : "");
  const text = working || (paused ? "muted" : "");
  const live = working !== "";

  return (
    <div
      className={`h-5 text-center text-[0.82rem] tracking-wide text-(--color-ink-2) ${
        live ? "status-live" : ""
      }`}
      aria-live="polite"
    >
      {text}
    </div>
  );
}
