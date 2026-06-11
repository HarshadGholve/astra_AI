/** Memory drawer — what she knows about you, visible and deletable.
 * Plan §2.5: memory must never be a black box. */

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { forgetMemory, getProfileName, listMemories } from "../lib/api";
import type { MemoryItem } from "../lib/types";

export function MemoryDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [name, setName] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    void listMemories().then(setMemories);
    void getProfileName().then(setName);
  }, [open]);

  const forget = async (id: number) => {
    await forgetMemory(id);
    setMemories((current) => current.filter((m) => m.id !== id));
  };

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            className="fixed inset-0 z-30 bg-black/40"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />
          <motion.aside
            className="glass fixed top-0 right-0 bottom-0 z-40 flex w-[340px] flex-col rounded-l-2xl"
            initial={{ x: 360 }}
            animate={{ x: 0 }}
            exit={{ x: 360 }}
            transition={{ type: "spring", stiffness: 300, damping: 32 }}
          >
            <div className="border-b border-white/6 px-5 pt-5 pb-4">
              <div className="wordmark text-lg text-(--color-ink)">Memory</div>
              <div className="mt-1 text-[0.8rem] text-(--color-ink-3)">
                {name ? `She knows you as ${name}.` : "She doesn't know your name yet."}
              </div>
            </div>

            <div className="scroll-quiet flex-1 overflow-y-auto px-5 py-4">
              {memories.length === 0 ? (
                <div className="pt-8 text-center text-[0.85rem] text-(--color-ink-3)">
                  Nothing remembered yet.
                  <br />
                  Tell her something worth keeping.
                </div>
              ) : (
                <ul className="m-0 flex list-none flex-col gap-3 p-0">
                  {memories.map((memory) => (
                    <motion.li
                      key={memory.id}
                      layout
                      exit={{ opacity: 0, x: 24 }}
                      className="group rounded-xl border border-white/6 bg-white/3 px-3.5 py-3"
                    >
                      <div className="text-[0.88rem] leading-relaxed text-(--color-ink)">
                        {memory.text}
                      </div>
                      <div className="mt-1.5 flex items-center justify-between">
                        <span className="font-(family-name:--font-mono) text-[0.66rem] tracking-wider text-(--color-ink-3) uppercase">
                          {memory.kind}
                        </span>
                        <button
                          onClick={() => void forget(memory.id)}
                          className="cursor-pointer border-none bg-transparent text-[0.72rem] text-(--color-ink-3) opacity-0 transition-opacity group-hover:opacity-100 hover:text-(--color-error)"
                        >
                          forget
                        </button>
                      </div>
                    </motion.li>
                  ))}
                </ul>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
