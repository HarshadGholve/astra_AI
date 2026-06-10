# Smart Astra — Implementation Plan

> Single source of truth for the rewrite. Living document — update as decisions evolve.

---

## 0. Product brief

**One sentence:** A voice + chat companion that feels human, researches the web like an agent, remembers you across time, and lives on your desktop in a premium Apple-quiet interface.

**Priority order of capabilities:**

1. **Human-feel conversation.** Tone-aware listening, tone-matched speaking, persistent memory, coherent personality, great sense of humour.
2. **Web-agent.** Fast multi-source search, structured synthesis, multi-step planning (trip planning, research, comparisons).
3. **Premium UI.** Apple-grade polish — refined minimalism, subtle motion, rich materiality.
4. **OS actions.** Open files/apps, control browser, read screen. Secondary but supported.

**Non-goals (v1):**
- Multi-user / multi-tenant
- Mobile clients
- Plug-in marketplace
- Cloud-hosted SaaS

---

## 1. Architecture

### 1.1 High-level

Smart Astra is **two processes**:

1. **Daemon** (`apps/daemon/`) — long-running Python service. Owns voice I/O, the agent, memory, tools, scheduler. Speaks WebSocket + REST.
2. **Desktop app** (`apps/desktop/`) — Tauri 2 + React. Connects to the daemon via WebSocket. Can be closed without stopping the daemon.

This separation is non-negotiable: the user wanted *"keep talking when in background and perform simple tasks"*. The daemon is the assistant; the desktop app is its window.

### 1.2 System diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                  Tauri 2 Desktop App (React)                     │
│   System tray │ Chat │ Memory │ Tools │ Voice activity meter    │
└──────────────────────────────────┬───────────────────────────────┘
                                   │ WebSocket  (ws://127.0.0.1:8765)
                                   │ REST       (http://127.0.0.1:8765)
┌──────────────────────────────────▼───────────────────────────────┐
│             Smart Astra Daemon (FastAPI, asyncio)                │
│                                                                  │
│  ┌─────────────────┐    ┌────────────────────┐                   │
│  │   Voice Loop    │    │  Conversation Agent │                  │
│  │                 │    │     (LangGraph)     │                  │
│  │ openWakeWord    │    │                     │                  │
│  │ Silero VAD      │───▶│  perceive → recall  │                  │
│  │ faster-whisper  │    │     ↓               │                  │
│  │ + emotion clf   │    │   route → reason    │                  │
│  │                 │    │     ↓               │                  │
│  │ Sesame CSM TTS  │◀───│   tools → respond   │                  │
│  │   (tone-aware)  │    │     ↓               │                  │
│  └─────────────────┘    │  remember           │                  │
│                         └────────┬────────────┘                  │
│  ┌─────────────────┐             │                               │
│  │   Scheduler     │             ▼                               │
│  │  APScheduler    │    ┌────────────────────┐                   │
│  │ + event bus     │───▶│   MCP Tool Bus     │                   │
│  └─────────────────┘    │ ┌────┬────┬────┐   │                   │
│                         │ │web │ fs │ os │…  │                   │
│  ┌──────────────────────┴─┴────┴────┴────┴──┐                    │
│  │ Memory: Mem0 → Qdrant (vec) + SQLite (facts/schedule/user)   │
│  └───────────────────────────────────────────────────────────────┤
│                                                                  │
│  Observability: Langfuse traces • structlog • Prometheus metrics │
└──────────────────────────────────────────────────────────────────┘
        │                                              │
        ▼                                              ▼
  Local MCP servers                              Cloud APIs (LLM router)
  • filesystem  • shell                          • Groq (primary)
  • playwright  • screen-OCR                     • Cerebras (backup)
  • SearXNG     • Firecrawl                      • Ollama (offline)
```

### 1.3 Three concurrent loops inside the daemon

| Loop | Purpose | Cadence |
|---|---|---|
| **Voice loop** | wake-word → VAD → STT (+ emotion) → enqueue user turn → play TTS reply | always-on (sub-100ms wake latency) |
| **Agent loop** | dequeue user turn → LangGraph execution → publish events to WebSocket → stream TTS | per turn |
| **Proactive loop** | scheduled jobs + event triggers → notifier agent decides interrupt-worthiness → if yes, inject into agent loop | scheduler-driven |

All three communicate via an in-process **event bus** (asyncio queues + pub/sub), so the desktop app receives unified events (`state.changed`, `partial_transcript`, `agent.thought`, `tool.invoked`, `tts.chunk`, …).

---

## 2. Tech stack — every layer

### 2.1 Voice in

| Component | Choice | Notes |
|---|---|---|
| Audio capture | **sounddevice** | 16 kHz mono, 30 ms frames |
| Wake word | **[openWakeWord](https://github.com/dscripka/openWakeWord)** | Start with stock `hey_jarvis`; train custom `hey_astra` model from ~50 samples |
| VAD | **[Silero VAD v5](https://github.com/snakers4/silero-vad)** | Replaces WebRTC VAD; far better endpointing → fixes the 2s-cutoff bug |
| STT | **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** with **distil-large-v3** (CT2, int8) | Better than `base.en` on accent, still fast on CPU; falls back to `distil-small.en` on weak hardware |
| Tone / emotion classifier | **[emotion2vec+](https://github.com/ddlBoJack/emotion2vec)** (small variant, ONNX) | Runs in parallel with Whisper on the same audio buffer; outputs valence + arousal + categorical label |
| Speaker turn detection | **pyannote VAD** (optional later) | Differentiates user vs background voices in noisy rooms |

**Output of voice in:** `{ text: str, emotion: {label, valence, arousal}, audio_features: {pitch, energy, speech_rate}, audio_path?: str }`

### 2.2 Voice out

| Component | Choice | Notes |
|---|---|---|
| TTS — primary | **[Sesame CSM-1B](https://github.com/SesameAILabs/csm)** | Conversational Speech Model, open weights, tone-aware, can condition on emotion prompts. Best "feels human" choice today. |
| TTS — fallback | **[Supertonic](https://github.com/supertone-inc/supertonic)** | CPU-native ONNX runtime, RTF ≈ 0.3× on Pi, 10 stock voices, 31 languages incl. Hindi, MIT + OpenRAIL-M. Used when CSM is too slow or unavailable. Replaces Piper. |
| TTS — premium voice | **[F5-TTS](https://github.com/SWivid/F5-TTS)** | Zero-shot voice cloning for custom Astra voice. Deferred to Phase 8 — Supertonic's voice presets cover v1. |
| Audio playback | **sounddevice / pyaudio** | Streamed chunks |
| Speaking style controller | Custom module | Maps `emotion in` + agent intent → TTS style tokens (warmer / energetic / measured / gentle) |

### 2.3 LLM layer (hybrid)

A **model router** chooses per turn:

| Tier | Provider | Model | Used for |
|---|---|---|---|
| Fast classifier | Groq | `llama-3.1-8b-instant` | intent/route classification, memory triage, tool argument extraction |
| Heavy reasoning | Groq | `llama-3.3-70b-versatile` | conversation, planning, synthesis |
| Backup heavy | Cerebras | `llama3.3-70b` | when Groq rate-limits or 5xx |
| Offline | Ollama | `qwen2.5:3b-instruct` (Q4) | when no internet; degraded but never silent |
| Vision | Groq | `llama-3.2-90b-vision-preview` | screen reading, OCR confirmation |

**Router policy:**
- Network down → Ollama, set `degraded_mode=true` flag for UI.
- Token budget heavy (> 2k context) and reasoning needed → Groq 70B.
- Cheap tasks (yes/no classification, format conversion) → 8B.
- Three consecutive Groq failures within 30 s → flip to Cerebras for next 5 minutes.

All calls go through a thin `llm_router.py` that handles retries, fallback, and Langfuse tracing.

### 2.4 Agent framework

**[LangGraph](https://langchain-ai.github.io/langgraph/)** — stateful graph-based agents with persistence.

**The conversation graph (v1):**

```
START
  │
  ▼
perceive   ← normalizes incoming turn (text + emotion + audio features)
  │
  ▼
recall     ← Mem0 retrieve relevant memories + active user state
  │
  ▼
route      ← classifier: small_talk | research | plan | action | meta
  │
  ├──► reason ──► respond
  │                  │
  ├──► research ──► fetch_tools ──► synthesize ──► respond
  │
  ├──► plan ──► decompose ──► research ──► draft_plan ──► critique ──► respond
  │
  └──► action ──► tool_call ──► confirm_or_speak ──► respond
                                                      │
                                                      ▼
                                                   remember  ← Mem0 write
                                                      │
                                                      ▼
                                                     END
```

**Why LangGraph:**
- Built-in checkpointing → conversation can resume after a crash.
- Streamable nodes → UI can render thoughts/tool calls live.
- Human-in-the-loop interrupts → e.g. confirm "delete this file?" before tool runs.
- Has a mature ecosystem; alternatives (Pydantic-AI, CrewAI) are simpler but less battle-tested for this stateful workflow.

> **Phase 2 decision note (June 2026):** the Phase 2 graph is a straight line
> (`perceive → recall → route → reason → respond → remember`), so it shipped as
> a hand-rolled typed pipeline in `astra/agent/conversation.py` — same node
> names, same state shape, zero extra dependencies, and token streaming stays
> fully under our broker's control. LangGraph adoption is deferred to Phase 4,
> where the `research`/`plan` subgraphs and tool-confirmation interrupts are
> the features that actually justify it. Migration is mechanical because the
> node boundaries already match. The LLM router (`astra/llm/router.py`) talks
> to Groq, Cerebras, and Ollama through their shared OpenAI-compatible API via
> httpx — no provider SDKs.

### 2.5 Memory

Three layers, all persistent:

| Layer | Tech | What it stores |
|---|---|---|
| **Episodic memory** | **[Mem0](https://github.com/mem0ai/mem0)** over **[Qdrant](https://qdrant.tech)** | Conversation snippets, summaries, salient facts. Mem0 handles extraction, dedup, recency-decay, and retrieval. |
| **Structured memory** | **SQLite** (via SQLAlchemy) | User profile (name, timezone, preferences), recurring topics, scheduled intents (reminders), tool permissions, conversation index |
| **Working memory** | In-process | Current turn buffer, last N exchanges, current emotional state estimate, active focus |

**User model (the "learn me" layer):**

A small running document Mem0 maintains: communication style (terse vs chatty, casual vs formal), interests, current projects, mood history (7-day rolling), unanswered open loops. Rebuilt nightly by a summarizer agent and exposed read/write in the UI's Memory panel.

> **Phase 3 decision note (June 2026):** shipped a lean local implementation
> instead of Mem0 + Qdrant: a `MemoryStore` protocol
> (`astra/memory/types.py`) with a SQLite store, embeddings from Ollama's
> `nomic-embed-text` (feature-hashing fallback when Ollama is absent), and
> salience extraction via one fast-tier LLM call per exchange. Recall is
> brute-force cosine in-process — correct until the store holds tens of
> thousands of memories. Zero new services, zero new Python deps, and the
> daemon's `/memory` routes already expose the inspector the UI needs.
> Mem0 + Qdrant remain the documented upgrade path behind the same protocol
> if scale or extraction quality demands it. The nightly digest job arrives
> with the scheduler in Phase 7.

### 2.6 Tools — via MCP

Smart Astra is an **[MCP](https://modelcontextprotocol.io) host**. Tools are MCP servers, mostly running as subprocesses on localhost. Adding a new capability = adding an MCP server, not editing the agent.

**v1 MCP servers (built-in):**

| Server | Purpose | Tech |
|---|---|---|
| `web-search` | Fast multi-source web search | **SearXNG** self-hosted (Docker) — federates Google/Bing/DuckDuckGo without API keys |
| `web-fetch` | Page → clean markdown + structured extraction | **[Firecrawl](https://github.com/mendableai/firecrawl)** self-hosted (free, LLM-friendly) |
| `news` | Fresh news with recency filter | Wraps `web-search` with `time:day` and trusted-source list |
| `filesystem` | Read/list/search/open files | Anthropic's reference MCP filesystem server (Python port) |
| `shell` | Allowlisted commands (open apps, xdg-open URLs) | Custom thin server — strict allowlist + audit log |
| `browser` | Headed browser automation | **Playwright** MCP server |
| `screen` | Screenshot + OCR | mss + tesseract / Vision LLM |
| `clipboard` | Read/write clipboard | pyperclip |
| `calendar` | (later) | CalDAV |

**Travel planning** uses `web-search` + `web-fetch` orchestrated by the `plan` subgraph — no special "travel tool" needed.

> **Phase 4 decision note (June 2026):** shipped with the zero-infra pattern
> rather than mandatory Docker services. Search is a `SearchProvider`
> protocol: SearXNG is used automatically when its container is reachable;
> otherwise DuckDuckGo via the `ddgs` library — research works out of the
> box. Fetching uses `trafilatura` (pure-Python article extraction) instead
> of self-hosted Firecrawl; Firecrawl remains the upgrade if JS rendering is
> ever needed. The research subgraph lives in `astra/agent/research.py`
> (decompose → search → fetch → synthesize with [n] citations, streaming,
> events for the UI's source cards); routing is a fast-tier LLM classifier
> with a keyword-heuristic fallback. Exit criterion measured at 5.8 s
> against the 30 s target. MCP-server packaging of these tools arrives with
> Phase 6 alongside the OS tools.

### 2.7 Orchestrator / API

| Component | Choice |
|---|---|
| HTTP + WS server | **FastAPI** + **uvicorn** |
| Scheduler | **APScheduler 4** (async) |
| Event bus | asyncio queues + a `Broker` pub/sub helper |
| Config | **Pydantic Settings v2** + YAML overrides + UI-editable runtime config |
| Process supervisor | systemd user service on Linux |

### 2.8 Observability

| Concern | Tool |
|---|---|
| LLM/agent traces | **[Langfuse](https://langfuse.com)** (self-hosted via Docker) |
| Structured logs | **structlog** + JSON sink |
| Metrics | **prometheus_client** + a tiny built-in /metrics endpoint |
| Error tracking | **Sentry** self-hosted (optional, later) |

### 2.9 Desktop app

| Component | Choice |
|---|---|
| Shell | **Tauri 2** | Rust core, system webview — ~10 MB binary, < 50 MB RAM. Native system tray, global hotkeys, autostart. |
| Framework | **React 19** + **TypeScript 5** |
| Bundler | **Vite 6** |
| Styling | **Tailwind CSS v4** (new engine, CSS-first config) |
| Components | **shadcn/ui** (Radix primitives) — overridden heavily for Apple aesthetic |
| Motion | **Motion** (formerly Framer Motion) — spring physics |
| State | **Zustand** + **TanStack Query** for server state |
| WebSocket | Native WebSocket + a thin reconnecting client |
| Audio (UI viz) | **Web Audio API** + custom canvas viz |
| Icons | **Lucide** + custom SVGs for Astra brand |
| Typography | **Fraunces** (display, variable serif) + **Geist Sans** (UI/body) — both FOSS |

See [`UI_DESIGN.md`](UI_DESIGN.md) for the aesthetic spec.

### 2.10 Packaging & distribution

| Layer | Tool |
|---|---|
| Python deps & venv | **uv** (10× faster than pip/poetry) |
| Lockfile | `uv.lock` |
| Linting | **ruff** (format + lint) |
| Types | **mypy** (strict on core, relaxed on glue) |
| Tests | **pytest** + **pytest-asyncio** + **respx** (HTTP mocks) + **VCR** for LLM replays |
| Pre-commit | **pre-commit** hooks |
| Daemon container | Docker (optional) for Qdrant + SearXNG + Firecrawl + Langfuse |
| Desktop installer | Tauri 2 bundler — `.deb` and `.AppImage` for Linux |

---

## 3. The "feels human" subsystem

This is the differentiator. It's not a single component — it's a discipline applied across the stack.

### 3.1 Listening: tone-aware perception

- **Emotion classifier** runs in parallel with STT on every captured utterance.
- Output (`label`, `valence -1..1`, `arousal 0..1`, `pitch`, `energy`, `rate`) becomes part of the perceived turn.
- The `perceive` node attaches a 7-day rolling emotional baseline so a calm "I'm fine" after a high-stress baseline reads differently than after a chill one.

### 3.2 Reasoning: persona + user model

- **System prompt** is a curated successor to [`astra_os/prompts/prompts.py`](../astra_os/prompts/prompts.py) — Astra as a warm, intelligent companion, not a butler.
- **Memory injection** picks 3–7 relevant memories + the live user-model digest, formatted compactly.
- Astra is instructed never to perform "service speak" ("Certainly! I'd be happy to…") — short, real, human.

### 3.3 Speaking: tone-matched delivery

- The `respond` node emits **`(text, style_directive)`** pairs to the TTS engine.
- A **speaking-style controller** maps `{emotion in, intent, response sentiment}` → `{warmth, energy, pace, pause_strategy}` style tokens for Sesame CSM.
- E.g. user sounds tired late evening → Astra speaks slower, softer, with longer pauses. User excited about plans → Astra matches energy.

### 3.4 Continuity: nightly digest

- A scheduled job at 03:00 local runs a `summarizer` agent over the day's transcripts → updates the user model, prunes duplicate memories, surfaces "open loops" (things you mentioned but didn't resolve) for Astra to optionally bring up next time.

---

## 4. Phased roadmap

Time estimates assume part-time evening work. Adjust for your pace.

### Phase 0 — Foundations (3–4 days)
- `uv` project setup, ruff + mypy + pytest + pre-commit configured
- Docker compose: Qdrant + SearXNG + Firecrawl + Langfuse
- FastAPI skeleton with `/health`, `/ws`, structured logging, Langfuse client
- CI: GitHub Actions running lint + tests on push
- **Exit criteria:** `uv run smart-astra` starts the daemon and `/health` returns 200

### Phase 1 — Voice spine (5–7 days)
- openWakeWord + Silero VAD + faster-whisper distil-large-v3 + emotion2vec wired into a `VoiceLoop` class
- Sesame CSM TTS streaming output, with a "neutral" style for now
- Trivial echo agent (no LLM yet) — prove the pipeline
- WebSocket emits `state.changed`, `partial_transcript`, `final_transcript`, `tts.chunk`
- **Exit criteria:** "hey jarvis, hello" → spoken echo in < 1.2 s, emotion label logged

### Phase 2 — Agent + LLM router (5–7 days)
- LangGraph skeleton with `perceive → recall(stub) → route → reason → respond → remember(stub)` nodes
- `llm_router.py` with Groq primary + Cerebras backup + Ollama offline
- Personality system prompt ported and refined
- Langfuse tracing every LLM call
- **Exit criteria:** Full voice conversation works, sub-2 s first-token, fluent personality

### Phase 3 — Memory (5–7 days)
- Mem0 + Qdrant integration; SQLite schema for user profile + scheduled intents
- `recall` and `remember` nodes do real work
- Nightly digest job
- Tone-aware speaking controller maps emotion → Sesame style tokens
- **Exit criteria:** Tell Astra your name + a preference today → next session it greets you by name and respects the preference

### Phase 4 — Web agent (7–10 days)
- `web-search` (SearXNG) + `web-fetch` (Firecrawl) MCP servers
- `research` subgraph: decompose → search → fetch top-N → synthesize with citations
- `plan` subgraph: decompose → research → draft → critique → respond
- UI shows live source list as Astra reads
- **Exit criteria:** "Plan me a weekend in Pondicherry under ₹15k" returns a structured plan with sources in < 30 s

### Phase 5 — Desktop UI (10–14 days)
- Tauri 2 + React scaffold, Apple-aesthetic design system (see `UI_DESIGN.md`)
- Connects to daemon WS; renders state, transcripts, streamed responses, source cards
- System tray: status dot, quick mute, "open Astra" hotkey (⌃Space)
- Memory inspector (read user model, edit/delete memories)
- Voice activity meter, emotion glyph, agent thought timeline
- **Exit criteria:** All flows usable without leaving the app; passes a "would I show this to a designer friend?" test

### Phase 6 — OS actions (5–7 days)
- `filesystem`, `shell` (allowlist), `browser`, `clipboard`, `screen` MCP servers
- Tool confirmation flow (human-in-loop) for destructive ops
- Audit log in UI
- **Exit criteria:** "Open my resume", "search Stack Overflow for X and read me the top answer", "what's on my screen?" all work

### Phase 7 — Proactive behavior (5–7 days)
- APScheduler-backed time triggers + event triggers (idle, calendar)
- `notifier` agent: scores interrupt-worthiness, respects quiet hours / DND
- Daily briefing at user-configured time
- **Exit criteria:** "Remind me to call mom at 6 pm" → at 6 pm Astra speaks unprompted, only if you're not in DND

### Phase 8 — Polish (ongoing)
- Custom `hey_astra` wake word (train from your voice samples)
- F5-TTS voice cloning for a signature Astra voice
- Tests: agent unit tests with VCR'd LLM responses; voice loop integration tests with synthetic audio
- One-command installer (`./install.sh`) + systemd user service
- Mobile companion (later — out of v1 scope)

**Total v1 estimate:** ~7–10 weeks of focused part-time work.

---

## 5. Critical design decisions (and why)

| Decision | Choice | Alternatives considered | Reason |
|---|---|---|---|
| Agent framework | LangGraph | Pydantic-AI, CrewAI, AutoGen, custom | Stateful + persistent + streamable + mature |
| Tool protocol | MCP | Custom plugin API, LangChain Tools | 2026 standard; future-proof; rich ecosystem |
| Memory layer | Mem0 + Qdrant + SQLite | Letta, raw Qdrant, Postgres+pgvector | Mem0's extraction/dedup is genuinely good; Qdrant is CPU-friendly |
| TTS | Sesame CSM (primary) + Supertonic (fallback) | Piper, Edge-TTS, ElevenLabs, XTTS, F5-TTS | CSM is the only open option that's tone-aware *and* natural-sounding; Supertonic is the fastest CPU-native TTS with non-mechanical timbre and multilingual coverage |
| LLM primary | Groq Llama 3.3 70B | OpenAI, Anthropic, local 70B | Free tier, fastest inference on the planet, good enough quality |
| Desktop shell | Tauri 2 | Electron, Wails, native | 10× smaller, faster, real native tray, Rust core |
| Daemon language | Python | TypeScript, Rust | The voice/ML ecosystem is in Python; the daemon is glue + agents |
| Web search | SearXNG + Firecrawl | Tavily, Brave Search API, Serper | Self-hosted = free + private; Firecrawl extraction beats raw HTML |

---

## 6. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Sesame CSM too slow on CPU | First-token streaming + Supertonic fallback for short replies; benchmark in Phase 1, decide; if CSM fails outright, promote Supertonic to primary and accept inline expression tags in place of continuous emotion conditioning |
| Wake word false-positives at night | Tunable sensitivity + "Do Not Disturb" mode + log all triggers for review |
| LLM hallucination during research | All research outputs cite sources; UI shows source cards; agent self-critiques in `plan` graph |
| Memory bloat over months | Mem0 dedup + monthly compaction job + UI-driven manual deletion |
| User feels surveilled by emotion classifier | Privacy by default: all audio + emotion data local-only, never sent to cloud; can disable from UI |
| Groq rate limits | Cerebras backup + Ollama offline fallback; router handles transparently |
| Audio device errors (seen in old project's logs) | Auto-reconnect on `PortAudioError`; surface device chooser in UI |

---

## 7. What gets ported from `astra_os`

| From old project | To new project | Treatment |
|---|---|---|
| [`prompts/prompts.py`](../astra_os/prompts/prompts.py) — personality system prompt | `apps/daemon/agent/persona.py` | Refine, tighten, template with memory injection |
| [`actions/`](../astra_os/actions/) — open app, close app, list files, etc. | `apps/daemon/tools/mcp_shell/` + `mcp_filesystem/` | Re-implement as MCP tools |
| [`config/settings.py`](../astra_os/config/settings.py) | `apps/daemon/config/` | Pydantic Settings + YAML + UI runtime config |
| [`models/vosk-model-small-en-in/`](../astra_os/models/) | — | Discard — replaced by openWakeWord + Whisper |
| Voice loop | — | Discard — full rewrite |
| Intent router | — | Discard — LangGraph replaces |

---

## 8. Open questions (decide before Phase 1)

1. **Wake word phrase.** "Hey Astra" custom-trained, or "Hey Jarvis" stock until later? --> Hey Astra
2. **Default TTS voice.** Sesame stock voice initially, or wait and clone one you like with F5-TTS? --> Any Default
3. **Cloud account ceiling.** Stay on Groq free tier only, or budget ~$5/month for Cerebras paid tier as insurance? -- Free Only
4. **System service vs. manual start.** Auto-start the daemon on login (systemd) from day one, or run manually during dev? --> Run manually
5. **Daily briefing time + content.** What does the morning hello look like — weather + calendar + open loops? --> Friendly greetings

---

## 9. Next concrete actions

When you say "go":

1. Land Phase 0 scaffold: `pyproject.toml`, `docker-compose.yml`, FastAPI skeleton, `.env.example`, GitHub Actions CI.
2. Open a GitHub repo (or stay local — your call).
3. Pick wake word + default TTS voice from question 1 + 2 above.

Then we start Phase 1.
