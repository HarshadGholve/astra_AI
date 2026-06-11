/** Store reducer — daemon events → UI state. */

import { beforeEach, describe, expect, it, vi } from "vitest";
import { useAstra } from "./store";

const handle = (event: Record<string, unknown>) =>
  useAstra.getState().handleEvent(event as never);

beforeEach(() => {
  useAstra.getState().reset();
});

describe("voice events", () => {
  it("tracks voice state and clears detail on idle", () => {
    handle({ type: "voice.state_changed", state: "listening", previous: "waking" });
    expect(useAstra.getState().voiceState).toBe("listening");

    handle({ type: "research.started", question: "q", queries: [] });
    expect(useAstra.getState().statusDetail).not.toBe("");

    handle({ type: "voice.state_changed", state: "idle", previous: "speaking" });
    expect(useAstra.getState().statusDetail).toBe("");
  });

  it("final transcript becomes a user message", () => {
    handle({ type: "voice.final_transcript", text: "  hello there ", duration_ms: 900 });
    const messages = useAstra.getState().messages;
    expect(messages).toHaveLength(1);
    expect(messages[0]).toMatchObject({ role: "user", text: "hello there" });
  });

  it("tts chunks update the pulse clock", () => {
    expect(useAstra.getState().pulseAt).toBe(0);
    handle({ type: "voice.tts_chunk", sequence: 1, duration_ms: 30, final: false });
    expect(useAstra.getState().pulseAt).toBeGreaterThan(0);
  });

  it("voice.paused events set mute state", () => {
    handle({ type: "voice.paused", paused: true });
    expect(useAstra.getState().paused).toBe(true);
    handle({ type: "voice.paused", paused: false });
    expect(useAstra.getState().paused).toBe(false);
  });
});

describe("togglePaused", () => {
  it("is optimistic and confirms via the API", async () => {
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        calls.push(url);
        return { ok: true, json: async () => ({ paused: true }) };
      }),
    );
    await useAstra.getState().togglePaused();
    expect(useAstra.getState().paused).toBe(true);
    expect(calls[0]).toContain("/voice/pause");
    vi.unstubAllGlobals();
  });

  it("rolls back when the daemon is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("refused");
      }),
    );
    await useAstra.getState().togglePaused();
    expect(useAstra.getState().paused).toBe(false);
    vi.unstubAllGlobals();
  });
});

describe("token streaming", () => {
  it("streams into one pending astra message, then settles", () => {
    handle({ type: "agent.token", text: "Hel", done: false });
    handle({ type: "agent.token", text: "lo.", done: false });

    let messages = useAstra.getState().messages;
    expect(messages).toHaveLength(1);
    expect(messages[0]).toMatchObject({ role: "astra", text: "Hello.", pending: true });

    handle({ type: "agent.token", text: "", done: true });
    messages = useAstra.getState().messages;
    expect(messages[0].pending).toBe(false);
  });

  it("a new stream after settle starts a new message", () => {
    handle({ type: "agent.token", text: "one", done: false });
    handle({ type: "agent.token", text: "", done: true });
    handle({ type: "agent.token", text: "two", done: false });

    const messages = useAstra.getState().messages;
    expect(messages).toHaveLength(2);
    expect(messages[1]).toMatchObject({ text: "two", pending: true });
  });
});

describe("research events", () => {
  it("sources attach to the in-flight reply, deduped, even before tokens", () => {
    handle({ type: "research.source_found", title: "A", url: "https://a.example" });
    handle({ type: "agent.token", text: "answer", done: false });
    handle({ type: "research.source_found", title: "A again", url: "https://a.example" });
    handle({ type: "research.source_found", title: "B", url: "https://b.example" });
    handle({ type: "agent.token", text: "", done: true });

    const messages = useAstra.getState().messages;
    expect(messages).toHaveLength(1);
    expect(messages[0].text).toBe("answer");
    expect(messages[0].sources?.map((s) => s.url)).toEqual([
      "https://a.example",
      "https://b.example",
    ]);
  });

  it("page reads narrate with the domain only", () => {
    handle({ type: "research.page_read", url: "https://www.stayvista.com/blog/x", chars: 4000 });
    expect(useAstra.getState().statusDetail).toBe("reading stayvista.com…");
  });
});

describe("sendText", () => {
  it("falls back to the POST reply when no tokens streamed", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        json: async () => ({ reply: "from post", sources: [] }),
      })),
    );

    await useAstra.getState().sendText("hi there");
    const messages = useAstra.getState().messages;
    expect(messages).toHaveLength(2);
    expect(messages[0]).toMatchObject({ role: "user", text: "hi there" });
    expect(messages[1]).toMatchObject({ role: "astra", text: "from post" });
    vi.unstubAllGlobals();
  });

  it("merges POST sources into the streamed reply without duplicates", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        // Simulate the socket streaming during the request.
        handle({ type: "research.source_found", title: "A", url: "https://a.example" });
        handle({ type: "agent.token", text: "streamed", done: false });
        return {
          ok: true,
          json: async () => ({
            reply: "streamed",
            sources: [
              { title: "A", url: "https://a.example" },
              { title: "C", url: "https://c.example" },
            ],
          }),
        };
      }),
    );

    await useAstra.getState().sendText("research something?");
    const messages = useAstra.getState().messages;
    const astra = messages[messages.length - 1];
    expect(astra.text).toBe("streamed");
    expect(astra.pending).toBe(false);
    expect(astra.sources?.map((s) => s.url)).toEqual([
      "https://a.example",
      "https://c.example",
    ]);
    vi.unstubAllGlobals();
  });

  it("shows a graceful line when the daemon is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("refused");
      }),
    );
    await useAstra.getState().sendText("anyone home?");
    const messages = useAstra.getState().messages;
    expect(messages[messages.length - 1].text).toContain("daemon");
    vi.unstubAllGlobals();
  });
});
