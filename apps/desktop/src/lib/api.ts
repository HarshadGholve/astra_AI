/** REST calls to the daemon. */

import { DAEMON_HTTP } from "./types";
import type { MemoryItem, Source } from "./types";

export async function postChat(
  text: string,
  history: string[],
): Promise<{ reply: string; sources: Source[] }> {
  const response = await fetch(`${DAEMON_HTTP}/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text, history }),
  });
  if (!response.ok) throw new Error(`chat failed: ${response.status}`);
  return response.json();
}

export async function listMemories(): Promise<MemoryItem[]> {
  const response = await fetch(`${DAEMON_HTTP}/memory`);
  if (!response.ok) return [];
  return response.json();
}

export async function forgetMemory(id: number): Promise<void> {
  await fetch(`${DAEMON_HTTP}/memory/${id}`, { method: "DELETE" });
}

export async function getProfileName(): Promise<string | null> {
  const response = await fetch(`${DAEMON_HTTP}/memory/profile`);
  if (!response.ok) return null;
  const body = (await response.json()) as { name: string | null };
  return body.name;
}

export async function setVoicePaused(paused: boolean): Promise<boolean> {
  const response = await fetch(`${DAEMON_HTTP}/voice/${paused ? "pause" : "resume"}`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(`voice ${paused ? "pause" : "resume"} failed`);
  return ((await response.json()) as { paused: boolean }).paused;
}

export async function getVoiceState(): Promise<{ running: boolean; paused: boolean }> {
  const response = await fetch(`${DAEMON_HTTP}/voice/state`);
  if (!response.ok) return { running: false, paused: false };
  const body = (await response.json()) as { running: boolean; paused: boolean };
  return { running: body.running, paused: body.paused };
}
