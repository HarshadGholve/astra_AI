/** Astra's client state — one zustand store, fed by the daemon's events.
 *
 * The daemon is single-user: any in-flight token stream belongs to the
 * current turn, so streaming needs no correlation IDs. Voice turns arrive
 * purely via WebSocket; typed turns are a POST whose tokens *also* stream
 * back over the socket, with the response as a fallback when offline.
 */

import { create } from "zustand";
import { postChat, setVoicePaused } from "./lib/api";
import type { Connection, DaemonEvent, Message, Source, VoiceState } from "./lib/types";

let nextId = 0;
const newId = () => `m${++nextId}`;

const domain = (url: string): string => {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
};

interface AstraState {
  connection: Connection;
  voiceState: VoiceState;
  /** Specific verb under the orb: "reading stayvista.com…" */
  statusDetail: string;
  messages: Message[];
  /** Timestamp of the latest TTS chunk — drives the orb's speaking pulse. */
  pulseAt: number;
  /** A typed turn is in flight. */
  busy: boolean;
  /** Her ears are off — wake word and follow-up listening disabled. */
  paused: boolean;

  setConnection: (connection: Connection) => void;
  setPaused: (paused: boolean) => void;
  togglePaused: () => Promise<void>;
  handleEvent: (event: DaemonEvent) => void;
  sendText: (text: string) => Promise<void>;
  reset: () => void;
}

/** Append streaming content to the open astra message, or start one. */
const appendToOpen = (messages: Message[], patch: Partial<Message>): Message[] => {
  const last = messages[messages.length - 1];
  if (last && last.role === "astra" && last.pending) {
    const merged: Message = {
      ...last,
      ...patch,
      text: last.text + (patch.text ?? ""),
      sources: patch.sources
        ? dedupeSources([...(last.sources ?? []), ...patch.sources])
        : last.sources,
    };
    return [...messages.slice(0, -1), merged];
  }
  return [
    ...messages,
    {
      id: newId(),
      role: "astra",
      text: patch.text ?? "",
      sources: patch.sources ? dedupeSources(patch.sources) : undefined,
      pending: true,
      at: Date.now(),
    },
  ];
};

const dedupeSources = (sources: Source[]): Source[] => {
  const seen = new Set<string>();
  return sources.filter((s) => !seen.has(s.url) && seen.add(s.url));
};

const finalizeOpen = (messages: Message[]): Message[] =>
  messages.map((m) => (m.pending ? { ...m, pending: false } : m));

export const useAstra = create<AstraState>((set, get) => ({
  connection: "connecting",
  voiceState: "idle",
  statusDetail: "",
  messages: [],
  pulseAt: 0,
  busy: false,
  paused: false,

  setConnection: (connection) => set({ connection }),

  setPaused: (paused) => set({ paused }),

  togglePaused: async () => {
    const target = !get().paused;
    set({ paused: target }); // optimistic — the daemon event reconciles
    try {
      await setVoicePaused(target);
    } catch {
      set({ paused: !target });
    }
  },

  handleEvent: (event) => {
    switch (event.type) {
      case "voice.state_changed": {
        const state = event.state as VoiceState;
        set({ voiceState: state, ...(state === "idle" ? { statusDetail: "" } : {}) });
        break;
      }

      case "voice.final_transcript": {
        const text = String(event.text ?? "").trim();
        if (!text) break;
        set((s) => ({
          messages: [...s.messages, { id: newId(), role: "user", text, at: Date.now() }],
        }));
        break;
      }

      case "agent.token": {
        if (event.done) {
          set((s) => ({ messages: finalizeOpen(s.messages), statusDetail: "" }));
        } else {
          const text = String(event.text ?? "");
          if (text) set((s) => ({ messages: appendToOpen(s.messages, { text }) }));
        }
        break;
      }

      case "research.started":
        set({ statusDetail: "searching the web…" });
        break;

      case "research.source_found": {
        const source: Source = {
          title: String(event.title ?? ""),
          url: String(event.url ?? ""),
        };
        if (!source.url) break;
        set((s) => ({
          messages: appendToOpen(s.messages, { text: "", sources: [source] }),
        }));
        break;
      }

      case "research.page_read":
        set({ statusDetail: `reading ${domain(String(event.url ?? ""))}…` });
        break;

      case "voice.tts_chunk":
        set({ pulseAt: Date.now() });
        break;

      case "voice.paused":
        set({ paused: Boolean(event.paused) });
        break;

      case "voice.error":
        set({ statusDetail: "" });
        break;

      default:
        break;
    }
  },

  sendText: async (raw) => {
    const text = raw.trim();
    if (!text || get().busy) return;

    // History from settled messages, the shape the daemon expects.
    const history = get()
      .messages.filter((m) => !m.pending)
      .slice(-16)
      .map((m) => `${m.role === "user" ? "user" : "astra"}: ${m.text}`);

    set((s) => ({
      busy: true,
      messages: [...s.messages, { id: newId(), role: "user", text, at: Date.now() }],
    }));

    try {
      const { reply, sources } = await postChat(text, history);
      set((s) => {
        const open = s.messages.find((m) => m.pending && m.role === "astra");
        if (open) {
          // Tokens streamed in over the socket; just settle and merge sources.
          return {
            busy: false,
            statusDetail: "",
            messages: s.messages.map((m) =>
              m.pending && m.role === "astra"
                ? {
                    ...m,
                    text: m.text || reply,
                    pending: false,
                    sources: dedupeSources([...(m.sources ?? []), ...sources]),
                  }
                : m,
            ),
          };
        }
        // Socket was quiet (offline?) — the response is all we have.
        return {
          busy: false,
          statusDetail: "",
          messages: [
            ...s.messages,
            {
              id: newId(),
              role: "astra",
              text: reply,
              sources: sources.length ? sources : undefined,
              at: Date.now(),
            },
          ],
        };
      });
    } catch {
      set((s) => ({
        busy: false,
        statusDetail: "",
        messages: [
          ...s.messages,
          {
            id: newId(),
            role: "astra",
            text: "I couldn't reach the daemon. Is it running?",
            at: Date.now(),
          },
        ],
      }));
    }
  },

  reset: () =>
    set({
      messages: [],
      statusDetail: "",
      voiceState: "idle",
      busy: false,
      paused: false,
    }),
}));
