/** Minimal top bar — wordmark, connection truth, memory. */

import { useAstra } from "../store";

export function Titlebar({ onMemory }: { onMemory: () => void }) {
  const connection = useAstra((s) => s.connection);

  return (
    <header className="relative z-20 flex items-center justify-between px-6 pt-4 pb-2">
      <div className="wordmark text-[1.35rem] text-(--color-ink)">
        Astra
      </div>
      <div className="flex items-center gap-4">
        {connection !== "online" && (
          <span className="rounded-full border border-white/8 px-2.5 py-0.5 text-[0.7rem] tracking-wide text-(--color-ink-3)">
            {connection === "connecting" ? "connecting…" : "offline — retrying"}
          </span>
        )}
        <button
          onClick={onMemory}
          className="cursor-pointer border-none bg-transparent text-[0.8rem] tracking-wide text-(--color-ink-3) transition-colors hover:text-(--color-ink-2)"
        >
          Memory
        </button>
      </div>
    </header>
  );
}
