/** Reconnecting WebSocket client for the daemon's event stream.
 *
 * Read-only fan-out: every event goes to the handler; connection state
 * changes go to the status callback. Backoff 0.5s → 8s, resets on open.
 */

import type { Connection, DaemonEvent } from "./types";

export class DaemonSocket {
  private ws: WebSocket | null = null;
  private backoff = 500;
  private closed = false;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly url: string,
    private readonly onEvent: (event: DaemonEvent) => void,
    private readonly onStatus: (status: Connection) => void,
  ) {}

  connect(): void {
    if (this.closed) return;
    this.onStatus(this.ws === null ? "connecting" : "offline");

    const ws = new WebSocket(this.url);
    this.ws = ws;

    ws.onopen = () => {
      this.backoff = 500;
      this.onStatus("online");
    };

    ws.onmessage = (raw) => {
      try {
        const event = JSON.parse(raw.data as string) as DaemonEvent;
        if (typeof event.type === "string") this.onEvent(event);
      } catch {
        // Non-JSON frames are not ours to worry about.
      }
    };

    ws.onclose = () => {
      if (this.closed) return;
      this.onStatus("offline");
      this.timer = setTimeout(() => this.connect(), this.backoff);
      this.backoff = Math.min(this.backoff * 2, 8000);
    };

    ws.onerror = () => ws.close();
  }

  close(): void {
    this.closed = true;
    if (this.timer) clearTimeout(this.timer);
    this.ws?.close();
  }
}
