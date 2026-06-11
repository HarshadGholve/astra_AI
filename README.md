<div align="center">

# Smart Astra

***A voice and chat companion that listens like a friend,***
***reasons like an agent, and lives quietly on your desktop.***

</div>

---

> A great assistant doesn't just complete tasks — it understands you.

Smart Astra is a personal AI companion that runs on your own machine. It listens for your voice when you want it to, reads tone alongside words, remembers what you talked about yesterday, and reaches into the open web — and your operating system — when the conversation calls for it. It is the deliberate rewrite of an earlier prototype called `astra_os`, rebuilt from scratch around a single idea: assistants are better when they *feel* like someone, not something.

The project is in active planning and early-stage construction. The full technical and aesthetic briefs live in [`docs/`](docs/).

---

## A glimpse

```
You      09:41   (tired)  Hey Astra. Rough day.

Astra    09:41            Yeah, I can hear it. Want to talk it out,
                          or want me to find you something light to watch?

You      09:42            ...something light. Nothing intense.

Astra            [searching · letterboxd · imdb · 4 sources]
                          Three options under 100 minutes, all feel-good.
                          Want them ranked, or just one pick?

You      09:43            Just one. You pick.

Astra    09:43            Paddington 2. Trust me.
```

Not a future-vision mockup — the shape the system is built to produce: tone-aware listening, light personality, structured research underneath, no service-speak.

---

## The four pillars

1. **Conversation that feels human.**
   Tone-aware listening (emotion + prosody), tone-matched speaking via [Sesame CSM](https://github.com/SesameAILabs/csm), persistent memory across sessions, a deliberate personality that never says *"Certainly! I'd be happy to…"*.

2. **A real web agent.**
   Multi-source search via self-hosted [SearXNG](https://github.com/searxng/searxng), structured extraction via [Firecrawl](https://github.com/mendableai/firecrawl), and multi-step planning subgraphs for trips, comparisons, and research — every answer carries its citations.

3. **A premium, Apple-quiet desktop UI.**
   Tauri 2 + React. One signature visual — the Astra orb. Restrained motion. Frosted materials. The opposite of the modern "AI chat app".

4. **OS actions, on request.**
   Open files and apps, control a real browser, read the screen — through the [Model Context Protocol](https://modelcontextprotocol.io), gated behind explicit confirmation.

---

## Architecture at a glance

```
   Desktop  (Tauri 2 · React)
         │  WebSocket  +  REST   (127.0.0.1:8765)
         ▼
   ┌──────────────────────────────────────────────┐
   │  Daemon   (FastAPI · asyncio)                │
   │                                              │
   │   voice loop  ──▶  LangGraph agent  ──▶  tts │
   │                          │                   │
   │                  ┌───────┴────────┐          │
   │                  ▼                ▼          │
   │              Memory             MCP tools    │
   │          (Mem0 · Qdrant       (web · fs · sh │
   │           · SQLite)            · browser · …)│
   │                                              │
   │              LLM router  (Groq · Ollama)     │
   └──────────────────────────────────────────────┘
```

Two processes by design: a long-running Python **daemon** owns voice, memory, and the agent graph; a **desktop app** is the daemon's window — close it without stopping the assistant. Tools live behind MCP, so adding a capability means adding a server, not editing the agent.

For the full system diagram and the three concurrent loops that drive it, see [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

---

## The stack

| Layer            | Choice                                                          |
| ---------------- | --------------------------------------------------------------- |
| Wake word        | openWakeWord — custom `hey_astra` model                         |
| VAD              | Silero VAD v5                                                   |
| STT              | faster-whisper · `distil-large-v3` (CT2, int8)                  |
| Emotion          | emotion2vec+ (ONNX, small)                                      |
| TTS              | Sesame CSM-1B (tone-aware primary) · Supertonic (CPU-native fallback, 31 languages) |
| Agent graph      | LangGraph (checkpointed, streamable, interruptible)             |
| LLM — primary    | Groq · `llama-3.3-70b-versatile`                                |
| LLM — classifier | Groq · `llama-3.1-8b-instant`                                   |
| LLM — offline    | Ollama · `qwen2.5:3b-instruct` (Q4)                             |
| Memory           | Mem0 over Qdrant · SQLite for structured state                  |
| Tools            | MCP — filesystem, shell, browser, screen, clipboard, search     |
| Web search       | SearXNG (self-hosted, federated)                                |
| Web fetch        | Firecrawl (self-hosted, LLM-friendly extraction)                |
| API surface      | FastAPI + uvicorn                                               |
| Scheduler        | APScheduler 4 (async)                                           |
| Tracing          | Langfuse (self-hosted)                                          |
| Package manager  | uv                                                              |
| Desktop shell    | Tauri 2 (Rust core, system webview)                             |
| Frontend         | React 19 · TypeScript 5 · Tailwind v4 · Motion · Zustand        |
| Typography       | Fraunces (display) · Geist Sans & Mono (UI)                     |

Every choice is justified in [`docs/IMPLEMENTATION_PLAN.md §5`](docs/IMPLEMENTATION_PLAN.md#5-critical-design-decisions-and-why).

---

## Roadmap

| Phase | Theme                                            | Status      |
| ----- | ------------------------------------------------ | ----------- |
| 0     | Foundations — scaffolding, CI, docker-compose    | done        |
| 1a    | Voice spine — state machine, protocols, tests    | done        |
| 1b    | Voice spine — real wake / VAD / STT / emotion / TTS | done     |
| 2     | Agent + LLM router — persona, tiers, fallback    | done        |
| 3     | Memory — recall, extraction, profile, inspector  | done        |
| 4     | Web agent — research route with live citations   | done        |
| 5     | Desktop UI — the orb, live conversation surface  | done (web) — Tauri shell next |
| 1c    | Voice polish — Sesame CSM + emotion2vec + hey_astra | planned  |
| 6     | OS actions — filesystem, shell, browser, screen  | planned     |
| 7     | Proactive behavior — scheduler + notifier agent  | planned     |
| 8     | Polish — custom voice, installer, full test net  | ongoing     |

End-to-end estimate: roughly **7–10 weeks of focused evenings**. Phase-level exit criteria are in [`docs/IMPLEMENTATION_PLAN.md §4`](docs/IMPLEMENTATION_PLAN.md#4-phased-roadmap).

---

## Project layout

```
smart_astra/
├── apps/
│   ├── daemon/                  # Python service
│   │   ├── pyproject.toml       # uv + ruff + mypy + pytest config
│   │   ├── astra/               # the daemon package
│   │   │   ├── api/             # FastAPI · WebSocket · event bus
│   │   │   ├── config/          # Pydantic settings + YAML overrides
│   │   │   ├── observability/   # structlog · Langfuse client
│   │   │   ├── voice/           # wake · VAD · STT · TTS · emotion   (Phase 1)
│   │   │   ├── agent/           # LangGraph nodes + personas         (Phase 2)
│   │   │   ├── memory/          # Mem0 + SQLite + user model         (Phase 3)
│   │   │   ├── tools/           # MCP servers and bridges            (Phase 4+)
│   │   │   └── main.py          # uv run smart-astra entrypoint
│   │   └── tests/               # pytest — broker · ws · health · settings
│   └── desktop/                 # Tauri 2 + React — the chat surface (Phase 5)
├── infra/
│   └── searxng/                 # SearXNG instance config
├── docs/
│   ├── IMPLEMENTATION_PLAN.md
│   └── UI_DESIGN.md
├── docker-compose.yml           # Qdrant · SearXNG · Firecrawl · Langfuse
├── .github/workflows/ci.yml     # lint · typecheck · tests on push
├── .pre-commit-config.yaml
├── README.md
└── .gitignore
```

---

## Getting started

The project is in planning. The first runnable cut lands at the end of **Phase 0**.

When it does, the entry point will look like this:

```bash
# Local infra (Qdrant · SearXNG · Firecrawl · Langfuse)
docker compose up -d

# Daemon
uv sync
uv run smart-astra              # FastAPI daemon on 127.0.0.1:8765

# Desktop app (separate terminal)
pnpm --filter desktop install
pnpm --filter desktop tauri dev
```

A `./install.sh` and systemd user service will follow in Phase 8.

---

## Documentation

| Doc                                                  | What's inside                                                            |
| ---------------------------------------------------- | ------------------------------------------------------------------------ |
| [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) | Architecture, stack, phased roadmap, design decisions, risks      |
| [`docs/UI_DESIGN.md`](docs/UI_DESIGN.md)             | Aesthetic brief — color, typography, motion, the Astra orb               |

---

## Design language

The interface targets something specific: *Apple software you would actually pay for — quiet, dense with intention, materially rich.* The direction word is **refined**. Read [`docs/UI_DESIGN.md`](docs/UI_DESIGN.md) before contributing UI.

A few things this UI is **not**: gradient-mesh purple/pink, glowing chat bubbles, generic shadcn dashboard chrome, Inter on white. If a screen drifts toward any of those, redo it.

---

## Principles

A short list, written down on purpose so the project doesn't drift.

- **Local-first.** Audio, emotion, memory, and conversation state stay on disk. Cloud is for LLM inference and explicit web tools — nothing else.
- **No service-speak.** Astra does not say *"Certainly!"*, *"I'd be happy to"*, or *"As an AI…"*. Personality lives in the prompt and the TTS style controller, not in apology rituals.
- **Cite or stay quiet.** Anything Astra claims from the web is sourced; the UI surfaces those sources as first-class artifacts.
- **Confirm before consequence.** Destructive OS actions are gated. Memory writes are visible and editable.
- **Motion is meaning.** Animation confirms causality. It never decorates.

---

## License

Undecided — likely Apache-2.0 or MIT once v1 ships.

---

<div align="center">

*Built slowly, in the open, on purpose.*

</div>
