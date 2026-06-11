/** Wire types — mirrors the daemon's events (astra/voice/events.py). */

export type VoiceState =
  | "idle"
  | "waking"
  | "listening"
  | "transcribing"
  | "thinking"
  | "speaking"
  | "error";

export type Connection = "connecting" | "online" | "offline";

export interface Source {
  title: string;
  url: string;
}

export interface DaemonEvent {
  type: string;
  [key: string]: unknown;
}

export interface Message {
  id: string;
  role: "user" | "astra";
  text: string;
  /** Streaming in progress — caret shown, sources may still arrive. */
  pending?: boolean;
  sources?: Source[];
  at: number;
}

export interface MemoryItem {
  id: number;
  text: string;
  kind: string;
  created_at: string;
}

export const DAEMON_HTTP = "http://127.0.0.1:8765";
export const DAEMON_WS = "ws://127.0.0.1:8765/ws";
