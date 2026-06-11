/** Floating frosted composer — a thin gold line wakes when you focus. */

import { useState } from "react";
import { useAstra } from "../store";
import type { VoiceState } from "../lib/types";

const DOT_COLORS: Record<VoiceState, string> = {
  idle: "var(--color-ink-3)",
  waking: "var(--color-listening)",
  listening: "var(--color-listening)",
  transcribing: "var(--color-listening)",
  thinking: "var(--color-ink-2)",
  speaking: "var(--color-accent)",
  error: "var(--color-error)",
};

function MicGlyph({ muted }: { muted: boolean }) {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden>
      <rect x="9" y="3" width="6" height="11" rx="3" stroke="currentColor" strokeWidth="1.8" />
      <path
        d="M5 11a7 7 0 0 0 14 0M12 18v3"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      {muted && (
        <line
          x1="4"
          y1="4"
          x2="20"
          y2="20"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
}

export function Composer() {
  const [draft, setDraft] = useState("");
  const sendText = useAstra((s) => s.sendText);
  const busy = useAstra((s) => s.busy);
  const voiceState = useAstra((s) => s.voiceState);
  const connection = useAstra((s) => s.connection);
  const paused = useAstra((s) => s.paused);
  const togglePaused = useAstra((s) => s.togglePaused);

  const submit = () => {
    if (!draft.trim() || busy) return;
    void sendText(draft);
    setDraft("");
  };

  const dotColor = paused ? "var(--color-ink-3)" : DOT_COLORS[voiceState];

  return (
    <div className="pointer-events-none absolute right-0 bottom-0 left-0 z-20 flex justify-center px-6 pb-7">
      <div className="composer glass pointer-events-auto flex w-full max-w-[680px] items-center gap-3 rounded-2xl px-4 py-1.5">
        <button
          onClick={() => void togglePaused()}
          className="flex shrink-0 cursor-pointer items-center justify-center rounded-full border-none bg-transparent p-1 transition-colors duration-300"
          style={{
            color: dotColor,
            filter:
              !paused && voiceState !== "idle" ? `drop-shadow(0 0 6px ${dotColor})` : "none",
          }}
          title={paused ? "She isn't listening — click to resume" : "Listening — click to mute"}
          aria-label={paused ? "Resume listening" : "Mute"}
          aria-pressed={paused}
        >
          <MicGlyph muted={paused} />
        </button>
        <input
          className="composer-input min-w-0 flex-1 py-2.5"
          placeholder={
            connection !== "online"
              ? "Daemon offline — retrying…"
              : paused
                ? "Muted — type, or click the mic to resume"
                : "Say “hey jarvis” — or type"
          }
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
          disabled={busy}
          aria-label="Message Astra"
        />
        <button
          onClick={submit}
          disabled={busy || !draft.trim()}
          className="shrink-0 cursor-pointer rounded-full border-none bg-transparent px-2 py-1 font-(family-name:--font-mono) text-[0.8rem] text-(--color-accent) transition-opacity disabled:opacity-25"
          aria-label="Send"
        >
          ↵
        </button>
      </div>
    </div>
  );
}
