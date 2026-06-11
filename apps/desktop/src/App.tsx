/** Astra — the face.
 *
 * Two modes, one continuous space:
 *   HERO — the room is quiet: a large breathing orb, the invitation line.
 *   CONVERSATION — the orb docks small above the flowing transcript.
 * The orb never unmounts; Motion springs it between the two homes, so
 * Astra visibly *moves aside* to make room for the conversation.
 */

import { useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import { Composer } from "./components/Composer";
import { Conversation } from "./components/Conversation";
import { MemoryDrawer } from "./components/MemoryDrawer";
import { Orb } from "./components/Orb";
import { StatusLine } from "./components/StatusLine";
import { Titlebar } from "./components/Titlebar";
import { getVoiceState } from "./lib/api";
import { DaemonSocket } from "./lib/ws";
import { DAEMON_WS } from "./lib/types";
import type { VoiceState } from "./lib/types";
import { useAstra } from "./store";

const AMBIENT: Record<VoiceState, string> = {
  idle: "rgba(201,168,106,0.05)",
  waking: "rgba(111,179,255,0.07)",
  listening: "rgba(111,179,255,0.09)",
  transcribing: "rgba(111,179,255,0.06)",
  thinking: "rgba(158,158,170,0.06)",
  speaking: "rgba(201,168,106,0.10)",
  error: "rgba(226,106,106,0.07)",
};

export default function App() {
  const [memoryOpen, setMemoryOpen] = useState(false);
  const voiceState = useAstra((s) => s.voiceState);
  const hasMessages = useAstra((s) => s.messages.length > 0);

  // One socket for the app's lifetime + the daemon's current mute state.
  useEffect(() => {
    const { handleEvent, setConnection, setPaused } = useAstra.getState();
    const socket = new DaemonSocket(DAEMON_WS, handleEvent, setConnection);
    socket.connect();
    void getVoiceState().then(({ paused }) => setPaused(paused));
    return () => socket.close();
  }, []);

  const ambient = useMemo(() => AMBIENT[voiceState] ?? AMBIENT.idle, [voiceState]);

  return (
    <div className="grain relative flex h-full flex-col" style={{ ["--ambient" as string]: ambient }}>
      <div className="ambient" />
      <Titlebar onMemory={() => setMemoryOpen(true)} />

      {/* Orb home — springs between hero (large, centered) and dock (small). */}
      <div className={`relative z-10 flex flex-col items-center ${hasMessages ? "" : "flex-1 justify-center"}`}>
        <motion.div
          layout
          animate={{
            width: hasMessages ? 130 : 300,
            height: hasMessages ? 130 : 300,
          }}
          transition={{ type: "spring", stiffness: 110, damping: 22 }}
          className="relative"
        >
          <Orb />
        </motion.div>

        <StatusLine />

        {!hasMessages && (
          <motion.p
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.4, duration: 0.8 }}
            className="mt-4 text-[0.92rem] text-(--color-ink-3)"
          >
            Say hi when you're ready.
          </motion.p>
        )}
      </div>

      {hasMessages && <Conversation />}

      <Composer />
      <MemoryDrawer open={memoryOpen} onClose={() => setMemoryOpen(false)} />
    </div>
  );
}
