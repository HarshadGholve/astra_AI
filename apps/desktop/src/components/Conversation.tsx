/** The conversation surface.
 *
 * Astra has no bubble — her words are typeset straight onto the canvas,
 * because she's the room, not a guest in it. The user speaks in quiet
 * glass pills, right-aligned. Citations like [1] render as gold marks.
 */

import { useEffect, useRef } from "react";
import { motion } from "motion/react";
import { useAstra } from "../store";
import type { Message } from "../lib/types";
import { SourceChips } from "./SourceChips";

/** Render "text [1] more [2]" with styled citation marks. */
function withCitations(text: string) {
  const parts = text.split(/(\[\d+\])/g);
  return parts.map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    if (m) {
      return (
        <sup key={i} className="cite">
          {m[1]}
        </sup>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

function Bubble({ message }: { message: Message }) {
  if (message.role === "user") {
    return (
      <motion.div
        className="flex justify-end"
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 260, damping: 26 }}
      >
        <div className="user-pill max-w-[78%] px-4 py-2.5 text-[0.95rem] text-(--color-ink)">
          {message.text}
        </div>
      </motion.div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 260, damping: 26 }}
    >
      <div className="speaker-label mb-1.5">Astra</div>
      <div className="astra-prose whitespace-pre-wrap">
        {withCitations(message.text)}
        {message.pending && (
          <motion.span
            className="ml-0.5 inline-block h-[1.05em] w-[2px] translate-y-[3px] bg-(--color-accent)"
            animate={{ opacity: [1, 0.2, 1] }}
            transition={{ duration: 1.1, repeat: Infinity }}
          />
        )}
      </div>
      <SourceChips sources={message.sources ?? []} />
    </motion.div>
  );
}

export function Conversation() {
  const messages = useAstra((s) => s.messages);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  return (
    <div className="scroll-quiet min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto flex w-full max-w-[680px] flex-col gap-7 px-6 pt-2 pb-36">
        {messages.map((message) => (
          <Bubble key={message.id} message={message} />
        ))}
        <div ref={endRef} />
      </div>
    </div>
  );
}
