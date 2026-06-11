# Astra — Desktop

The face. A presence-first interface: a living canvas orb that breathes,
ripples cool-blue when she listens, swirls while she thinks, and pulses
gold in sync with every chunk of her actual speech. Her words are typeset
straight onto the canvas — no chat bubbles for the host; you speak in
quiet glass pills.

Built with Vite + React 19 + TypeScript, Tailwind v4 (CSS-first tokens),
Motion springs, zustand. Fraunces for the wordmark, Geist for everything
else. ~108 KB gzipped.

## Run

```bash
# 1. The daemon (from apps/daemon)
uv run smart-astra

# 2. The face (from apps/desktop)
npm install
npm run dev          # → http://localhost:1420
```

Everything is live off the daemon's WebSocket (`ws://127.0.0.1:8765/ws`):
state changes drive the orb and ambient room light, transcripts and
streamed tokens flow into the conversation, research sources spring in as
frosted chips while she reads, TTS chunks pulse the orb. Typing uses
`POST /chat` — tokens still stream over the socket; the response is the
offline fallback. The Memory drawer (top right) reads and deletes from
`/memory`.

## Layout

```
src/
├── components/
│   ├── Orb.tsx            # her body — layered 2D canvas, state-morphing
│   ├── Conversation.tsx   # her words on canvas; user in glass pills
│   ├── SourceChips.tsx    # frosted citation chips, springs + stagger
│   ├── Composer.tsx       # frosted bar, gold focus line, state dot
│   ├── StatusLine.tsx     # specific verbs: "reading stayvista.com…"
│   ├── MemoryDrawer.tsx   # what she knows about you, deletable
│   └── Titlebar.tsx
├── lib/
│   ├── ws.ts              # reconnecting daemon socket (0.5s → 8s backoff)
│   ├── api.ts             # /chat, /memory REST
│   └── types.ts           # wire types, mirrors astra/voice/events.py
├── store.ts               # zustand: events → UI state (10 tests)
└── styles.css             # design tokens, grain, glass, ambient light
```

## Checks

```bash
npm run test        # vitest — store/event-reducer tests
npm run typecheck   # tsc strict
npm run build       # typecheck + production bundle
```

## Mute / resume

The mic glyph in the composer toggles her ears: muted, the daemon stops
feeding the wake detector (and skips follow-up listening), the orb dims
to grey embers, and the status line reads "muted". State syncs both ways
over the socket (`voice.paused`) and survives reload via `/voice/state`.

## Native shell (Tauri 2)

```bash
npm run tauri dev      # native window wrapping the same app
npm run tauri build    # .deb + AppImage bundles
```

System packages: `libwebkit2gtk-4.1-dev` (installed) and, for the
eventual tray icon, `libayatana-appindicator3-dev`; AppImage/deb
bundling also wants `librsvg2-dev`. The daemon stays a separate
process — the shell is just her frame.
