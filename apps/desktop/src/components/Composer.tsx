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

export function Composer() {
  const [draft, setDraft] = useState("");
  const sendText = useAstra((s) => s.sendText);
  const busy = useAstra((s) => s.busy);
  const voiceState = useAstra((s) => s.voiceState);
  const connection = useAstra((s) => s.connection);

  const submit = () => {
    if (!draft.trim() || busy) return;
    void sendText(draft);
    setDraft("");
  };

  return (
    <div className="pointer-events-none absolute right-0 bottom-0 left-0 z-20 flex justify-center px-6 pb-7">
      <div className="composer glass pointer-events-auto flex w-full max-w-[680px] items-center gap-3 rounded-2xl px-4 py-1.5">
        <span
          className="h-2 w-2 shrink-0 rounded-full transition-colors duration-500"
          style={{
            background: DOT_COLORS[voiceState],
            boxShadow:
              voiceState !== "idle" ? `0 0 8px ${DOT_COLORS[voiceState]}` : "none",
          }}
          title={connection === "online" ? voiceState : "daemon offline"}
        />
        <input
          className="composer-input min-w-0 flex-1 py-2.5"
          placeholder={
            connection === "online" ? "Say “hey jarvis” — or type" : "Daemon offline — retrying…"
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
