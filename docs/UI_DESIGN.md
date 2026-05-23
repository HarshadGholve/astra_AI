# Smart Astra — UI Design Brief

> Aesthetic direction for the Tauri 2 desktop app. Drives every component decision.
> Authority on style: this doc + the [`frontend-design`](/home/harshad/Documents/Antigravity/Skills/frontend-design.md) skill.

---

## 1. The brief, in one paragraph

Smart Astra's interface should feel like a piece of Apple software you would actually pay for — quiet, dense with intention, materially rich. Not loud. Not "AI-flashy". Subtle gradients, real depth via shadows and blur, a single restrained accent, and a typographic voice that signals craft. The user should look at the window for thirty seconds before they notice everything that's happening inside it.

Bold direction word: **refined**.

What this is **not**: gradient mesh purple/pink, neon glass, glowing chat bubbles, generic shadcn dashboard chrome, Inter on white.

---

## 2. Aesthetic pillars

1. **Restraint.** Show one thing at a time, beautifully. Never bury the user under panels.
2. **Materiality.** Surfaces have weight — translucent layers, subtle shadows, gentle grain.
3. **Earned motion.** Animations are spring-physics-natural; they confirm causality, never decorate.
4. **Typographic voice.** A characterful display serif paired with a clean modern sans. Numbers are tabular.
5. **Color as accent.** Mostly neutral. One signature accent — used sparingly, never as a background fill.

---

## 3. Color system

### Palette (dark default — preferred)

```
--bg-base       : #0B0B0D    /* near-black, slight warm tint */
--bg-elevated   : #131316    /* card surfaces */
--bg-overlay    : rgba(255,255,255,0.04) /* glass tier 1 */
--bg-overlay-2  : rgba(255,255,255,0.07) /* glass tier 2 */

--text-primary  : #EDEDEF    /* not pure white — feels less harsh */
--text-secondary: #9A9AA2
--text-tertiary : #5C5C66
--text-on-accent: #0B0B0D

--border-subtle : rgba(255,255,255,0.06)
--border-strong : rgba(255,255,255,0.12)

--accent        : #C9A86A    /* warm pale gold — signature, single use */
--accent-soft   : rgba(201,168,106,0.12)

--listening     : #6FB3FF    /* cool — used only for state */
--speaking      : #C9A86A    /* warm gold pulses */
--thinking      : #9A9AA2    /* neutral shimmer */
--error         : #E26A6A
```

### Light mode (alternate)

```
--bg-base       : #F7F6F2    /* off-white, warm */
--bg-elevated   : #FFFFFF
--text-primary  : #15151A
--accent        : #8A6A2F    /* deeper gold for contrast */
```

**Rule:** the accent never paints a region. It outlines, underlines, or holds a single dot. Backgrounds stay neutral.

---

## 4. Typography

Both fonts are free and open-source.

| Role | Font | Use |
|---|---|---|
| Display | **[Fraunces](https://fonts.google.com/specimen/Fraunces)** | Variable serif. Used for the Astra wordmark, large headers, occasional accent text. Slight optical-size variation. |
| UI / body | **[Geist Sans](https://vercel.com/font)** | Vercel's open sans. Refined, geometric, modern. |
| Mono (logs, code, tool args) | **[Geist Mono](https://vercel.com/font)** | Same family. |

**Scale (rem):**

```
xs   0.75    /* metadata, timestamps */
sm   0.875   /* secondary text */
base 1.0     /* default body */
lg   1.125   /* emphasis */
xl   1.375   /* section titles */
2xl  1.75    /* page titles (Fraunces, optical 36) */
3xl  2.5     /* hero / welcome (Fraunces, optical 60) */
```

**Tracking:**
- Display sizes: slightly negative (-0.01em on xl+; -0.02em on 2xl+)
- Body: 0
- Small caps / metadata: +0.06em uppercase

**Numbers:** always `font-feature-settings: "tnum" 1, "ss01" 1;` for tabular alignment in the activity meter, timestamps, and source counts.

---

## 5. Spacing, geometry, density

- **Grid:** 8px base. All spacing is a multiple. Generous outer padding (32px on the chat surface), tighter inside cards (16–20px).
- **Border radius:** `12px` standard, `16px` for primary surfaces, `999px` for pills/dots. No sharp corners.
- **Window:** 980 × 720 default, resizable, minimum 720 × 560. Translucent Tauri window decoration (or hidden + custom titlebar).
- **Density:** comfortable. Default line-height 1.55 on body. Never crowded.

---

## 6. Surface treatment

- **Background**: subtle radial gradient from `#13131A` (top-left) → `#0B0B0D` (bottom-right), overlaid with a **3–4 % noise/grain texture** baked as a static SVG.
- **Cards & panels**: `--bg-elevated`, 1px border `--border-subtle`, `box-shadow: 0 1px 0 rgba(255,255,255,0.04) inset, 0 12px 32px -16px rgba(0,0,0,0.6)`.
- **Floating elements (command palette, source preview)**: `backdrop-filter: blur(24px) saturate(140%)`, layered on `rgba(11,11,13,0.6)`.
- **No solid black.** Pure black looks cheap. Always a hint of warmth or blue.

---

## 7. Motion

Library: **Motion (Framer Motion)**. All transitions use spring physics, not eased curves.

| Pattern | Spec |
|---|---|
| State changes (idle ↔ listening ↔ speaking) | spring `{ stiffness: 220, damping: 24 }` |
| Message appear | fade + 8px rise, stagger 30 ms between bubbles |
| Source card hover | scale 1.015, shadow deepens, 180 ms |
| Page transitions | crossfade 200 ms, no slide |
| Live wake-word/voice meter | physics-driven oscillation, not a sine wave |

**Forbidden:** bounce, elastic overshoot on UI elements, parallax decoration, gradient animations as background. Motion is *spare*.

---

## 8. The Astra orb (signature element)

The center of the empty-state UI is a single visual: a slowly rotating, softly lit sphere — the "Astra orb". It is the brand and the assistant's presence.

- Rendered with **Three.js / R3F** OR pure SVG with layered gradients + filter blur (start with SVG for performance).
- Idle: gentle breathing animation, ~6s period, very subtle.
- Listening: cool blue ripple emanates outward at audio peaks.
- Thinking: slow internal swirl, no outward motion.
- Speaking: warm gold pulses synced to the speech-rate envelope.
- Color shifts are *minute*. Never a disco.

This is the one place where the UI is allowed to be quietly mesmerizing.

---

## 9. Layout

```
┌────────────────────────────────────────────────────────────────┐
│  ●  Astra                              ⌘ K     ⚙           ─ □ │  ← custom titlebar (translucent)
├──────────────┬─────────────────────────────────────────────────┤
│              │                                                 │
│   Threads    │             [   Conversation surface   ]        │
│   ─────────  │                                                 │
│   ▸ Today    │   ────────                                      │
│     Trip to  │   Astra · 09:42                                 │
│     Pondi…   │   Morning, Harshad. You had three open loops    │
│   ▸ Yest.    │   from yesterday — want to pick one up?         │
│              │                                                 │
│   ─────────  │                                                 │
│   Memory     │              [ • • •  thinking ]                │
│   Tools      │                                                 │
│   Sources    │                                                 │
│              │                                                 │
│              │   ┌───── source cards (when researching) ─────┐ │
│              │   │  ◌  livemint.com   ◌  reuters.com   …    │ │
│              │   └───────────────────────────────────────────┘ │
│              │                                                 │
│              │   ──────────────────────────────────────────    │
│              │   ◉  Hold to talk · or type                  ↵  │ ← composer
└──────────────┴─────────────────────────────────────────────────┘
```

**Left rail (260 px):** threads + sections (Memory, Tools, Sources). Quiet. No icons-only — Apple uses labels.

**Main surface:** generous padding (40 px horizontal). Conversation flows top-down. No avatar circles — speaker is implied by alignment and a single label above the message.

**Composer:** floating, frosted, anchored to bottom. Hold-to-talk dot on the left pulses on press; live text composes as you speak.

**Source cards:** when Astra is researching, sources animate in as small frosted chips with favicon + domain. Click expands a preview drawer (no leaving the app).

---

## 10. Components — Apple-flavored shadcn

We use shadcn/ui as a base then override every component's defaults. Key overrides:

| Component | Override |
|---|---|
| `Button` | No filled primary by default — outline + subtle hover lift. Filled only for one CTA per surface. |
| `Input` | Bottom-border only, no full outline. Focus state animates a thin gold underline. |
| `Card` | Use elevated surface treatment from §6. No internal dividers — use spacing. |
| `Dialog` | Translucent background, 24px blur, spring-in from center. |
| `Tooltip` | Tiny, sans, low contrast, no arrow. |
| `Toast` | Bottom-right, slide+fade, dismissive — no celebrate emojis. |

---

## 11. Microcopy

- Astra never says "Certainly!", "I'd be happy to", "As an AI…". The persona prompt enforces this; the UI surfaces it visibly with thoughtful empty states.
- Empty state on first launch: *"Say hi when you're ready."*
- Error: *"Couldn't reach the model. Trying again."* — not "Error 503: connection refused".
- Loading: never "Loading…". Use specific verbs: *"Reading the article."*, *"Comparing prices."*

---

## 12. Accessibility (non-negotiable even for a personal app)

- All interactive elements keyboard-reachable
- Focus rings visible (using `accent` color)
- `prefers-reduced-motion` honored — disables orb breathing, replaces springs with instant transitions
- WCAG AA contrast on all text against background

---

## 13. References for the mood

When designing or critiquing a component, ask: *"Would this fit alongside…"*

- **Linear** (app) — restraint, typography, spring motion
- **Things 3** (app) — warmth, density, no-chrome surfaces
- **Arc Browser** — frosted glass done well
- **Cosmos** (Universe.app) — tactile, organic motion
- **Liquid Glass** macOS Sequoia treatment — backdrop blur calibrated correctly

If the answer is "no" — redo it.

---

## 14. The 5-second test

A designer friend opens the app for five seconds and closes it. Two questions:

1. Did they say "wait, what is this?" — good. We have presence.
2. Did they say "ah, another AI app." — bad. Start over.

Every screen ships only if the answer to (1) is yes.
