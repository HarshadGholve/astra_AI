# Smart Astra — Daemon

The always-on Python service. Owns voice I/O, the conversation agent, memory, tools, and the scheduler. Speaks WebSocket + REST on `127.0.0.1:8765`.

The desktop app (Tauri) is the daemon's window — close the app, the daemon keeps running.

---

## Quickstart

```bash
# from this directory
uv sync                               # install + create .venv
cp .env.example .env                  # optional overrides
uv run smart-astra                    # start the daemon

# in another terminal
curl http://127.0.0.1:8765/health
```

You should see:

```json
{ "status": "ok", "version": "0.0.1", "env": "dev", "persona": "Astra" }
```

OpenAPI docs (dev only): http://127.0.0.1:8765/docs

---

## Layout

```
astra/
├── api/                    # FastAPI app + WebSocket + event bus
│   ├── app.py              # create_app() factory
│   ├── events.py           # in-process pub/sub broker
│   └── routes/
│       ├── health.py       # /health, /readiness
│       └── ws.py           # /ws — desktop app's live channel
├── config/
│   └── settings.py         # Pydantic Settings v2 (ASTRA_* env vars)
├── observability/
│   ├── logging.py          # structlog setup
│   └── tracing.py          # Langfuse client (no-op when unconfigured)
├── llm/
│   ├── router.py           # Groq → Cerebras → Ollama fallback, streaming
│   └── types.py            # ChatMessage, ModelTier
├── agent/
│   ├── persona.py          # Astra's voice — system prompt assembly
│   ├── conversation.py     # perceive → recall → route → reason → respond
│   ├── echo.py             # Phase 1 fallback brain (no LLM)
│   └── build.py            # picks the brain based on what's reachable
├── memory/
│   ├── store.py            # SQLite + cosine recall + dedup + profile
│   ├── embedder.py         # Ollama nomic-embed-text · hashing fallback
│   └── extraction.py       # fast-tier LLM picks what's worth keeping
├── voice/                  # Phase 1 — loop, stages, real adapters
├── tools/                  # Phase 4+
└── main.py                 # uv run smart-astra entry
```

---

## Talk to Astra (no microphone needed)

The agent needs one LLM provider: set `ASTRA_GROQ_API_KEY` in `.env`
(free tier at console.groq.com), or have [Ollama](https://ollama.com)
running locally with a model pulled. With neither, the echo agent answers.

```bash
uv run smart-astra &

curl -s localhost:8765/chat -X POST -H 'content-type: application/json' \
     -d '{"text": "what should I cook tonight? something quick"}'
# {"reply":"Pasta with marinara and some garlic bread. Can't go wrong with that."}
```

Short greetings route to the fast model tier; everything else gets the
heavy one. If Groq rate-limits, the router slides to Cerebras, then to
local Ollama (logging `llm.degraded_mode`). Replies stream as
`agent.token` events over `/ws` while they generate.

---

## Configuration

All settings are read from environment variables prefixed `ASTRA_`, falling back to `.env` at the daemon root, falling back to defaults.

See [`.env.example`](.env.example) for the full surface. Defaults are sensible for local dev — no env file required.

---

## Development workflow

```bash
uv sync --all-extras                  # include dev deps
uv run ruff format .                  # format
uv run ruff check . --fix             # lint
uv run mypy                           # typecheck (strict)
uv run pytest                         # tests
uv run pytest --cov=astra             # with coverage
```

Pre-commit hooks run all of the above on staged files:

```bash
# from repo root
pre-commit install
pre-commit run --all-files
```

---

## Local infra

Memory, search, fetch, and tracing need Docker services. From the **repo root**:

```bash
docker compose up -d                  # start everything
docker compose up -d qdrant           # start one service
docker compose logs -f langfuse
docker compose down                   # stop, keep volumes
```

Services bind to `127.0.0.1` only:

| Service   | URL                       | Used for                     |
| --------- | ------------------------- | ---------------------------- |
| Qdrant    | http://127.0.0.1:6333     | Vector store (Mem0 backing)  |
| SearXNG   | http://127.0.0.1:8888     | Federated web search         |
| Firecrawl | http://127.0.0.1:3002     | Page → clean markdown        |
| Langfuse  | http://127.0.0.1:3000     | LLM trace explorer (web UI)  |

None of these are required for Phase 0 — the daemon boots without them.

---

## What's wired vs. stub (Phase 1b)

| Layer                | Status                                                                  |
| -------------------- | ----------------------------------------------------------------------- |
| FastAPI app          | live — `/health`, `/readiness`, `/ws`, OpenAPI                          |
| WebSocket            | live — welcome + ping/pong + broker fan-out                             |
| Event bus            | live — async pub/sub with slow-subscriber dropping                      |
| Structured logging   | live — structlog, dev console + JSON modes                              |
| Langfuse tracing     | client live — no-op when unconfigured                                   |
| Settings             | live — `ASTRA_*` env + `.env`                                           |
| Voice state machine  | live — IDLE → WAKING → LISTENING → TRANSCRIBING → THINKING → SPEAKING   |
| Voice loop scaffold  | live — runs in lifespan, publishes typed events to broker               |
| Audio I/O            | `MicrophoneSource` + `SpeakerSink` (sounddevice) — real / `SilentSource` synthetic |
| Wake word            | `OpenWakeWordDetector` (stock `hey_jarvis`) — real / `ManualWake` synthetic |
| VAD                  | `SileroVAD` (ONNX, ~2 MB) — real / `EnergyVAD` synthetic                |
| STT                  | `GroqWhisperSTT` (whisper-large-v3-turbo, ~300 ms) → `WhisperSTT` local → `ScriptedSTT` |
| Emotion              | `HeuristicEmotion` (RMS + pitch + ZCR) — real / `NeutralEmotion` synthetic |
| TTS                  | `SupertonicTTS` (supertonic-3, 44.1 → 16 kHz) — real / `SilentTTS` synthetic |
| Conversation agent   | live — persona + tone awareness + tier routing (`astra/agent/conversation.py`) |
| LLM router           | live — Groq → Cerebras → Ollama; per-model pools rotate on 429 (separate free-tier quotas per model) |
| Echo agent           | live — automatic fallback when no LLM provider is reachable             |
| Text chat            | live — `POST /chat`, same brain as voice, streams over `/ws`            |
| Memory               | live — SQLite + Ollama embeddings, LLM fact extraction, `/memory` API   |
| Web research         | live — route classifier → search (SearXNG/DuckDuckGo) → read pages → cited answer with live source events |
| MCP tools            | Phase 6                                                                 |

Set `ASTRA_VOICE_USE_REAL_ADAPTERS=true` (after `uv sync --extra voice`) to
swap in the real adapters. Each stage independently falls back to its
synthetic implementation if loading fails — check the `voice.*.real` /
`voice.*.fallback` lines in the startup log to see what's live.

## Voice — try it live

```bash
uv run smart-astra &                    # daemon starts with voice enabled
curl -s http://127.0.0.1:8765/voice/state
# {"running":true,"state":"idle"}

# in another terminal, subscribe to events:
websocat ws://127.0.0.1:8765/ws         # or any WS client

# back in the first terminal:
curl -X POST http://127.0.0.1:8765/voice/wake
```

You'll see `voice.wake_detected` then a state-transition stream over the
WebSocket. With the synthetic `SilentSource` there's no speech to capture,
so the loop times out the wake grace and returns to IDLE. The complete
WAKING → LISTENING → TRANSCRIBING → THINKING → SPEAKING → IDLE path is
exercised by `tests/test_voice_loop.py` against a `ScriptedSource` of loud
frames. Phase 1b adds the real microphone source.
