/** Frosted source chips — they spring in one by one as Astra reads. */

import { motion } from "motion/react";
import type { Source } from "../lib/types";

const domain = (url: string): string => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
};

export function SourceChips({ sources }: { sources: Source[] }) {
  if (!sources.length) return null;
  return (
    <div className="mt-3 flex flex-wrap gap-2">
      {sources.map((source, index) => {
        const host = domain(source.url);
        return (
          <motion.a
            key={source.url}
            href={source.url}
            target="_blank"
            rel="noreferrer"
            title={source.title}
            className="chip flex items-center gap-2 rounded-full py-1 pr-3 pl-1.5 text-[0.78rem] text-(--color-ink-2) no-underline"
            initial={{ opacity: 0, y: 6, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{ type: "spring", stiffness: 320, damping: 26, delay: index * 0.05 }}
          >
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-(--color-accent-soft) font-(family-name:--font-mono) text-[0.65rem] text-(--color-accent)">
              {host.charAt(0).toUpperCase()}
            </span>
            {host}
          </motion.a>
        );
      })}
    </div>
  );
}
