# ID-Torch — UI/UX Specification

> **Design document, written 2026-07-12.** It describes the target, not what is built. For what is built today see [ARCHITECTURE.md](../ARCHITECTURE.md) and [STATUS.md](STATUS.md). Parts of this design (for example the node-graph canvas and several top-bar items) are not built.

| Field    | Value                                                                                                                  |
|----------|------------------------------------------------------------------------------------------------------------------------|
| Document | UI/UX & Design System                                                                                                  |
| Version  | 1.0                                                                                                                    |
| Date     | 2026-07-12                                                                                                             |
| Related  | [00-product-vision.md](00-product-vision.md) §6, [01-srs.md](01-srs.md) NFR-5, [03-tech-stack.md](03-tech-stack.md) §1 |

---

## 1. Experience Principles

1. **A futuristic AI laboratory** — dark-first, luminous, precise. Premium from the first frame.
2. **Alive, never static** — every surface reflects real-time state; motion communicates intelligence, not decoration.
3. **One organism** — selecting a model updates visualizations; editing code updates diagrams; training updates metrics live; deployments update status. No manual refresh anywhere.
4. **Streaming by default** — AI content renders progressively (token streaming, skeleton→content morphs), never popping in as a block.
5. **Transparent AI** — plans, diffs, and step progress are first-class UI objects the user controls.
6. **Teach on demand** — learning mode layers explanations onto the same surfaces rather than a separate "docs area".

## 2. Design System

### 2.1 Color (dark theme primary)

| Token                            | Value                                                                                   | Use                                                       |
|----------------------------------|-----------------------------------------------------------------------------------------|-----------------------------------------------------------|
| `--bg-base`                      | `#0A0C10`                                                                               | app background (subtle animated radial gradients allowed) |
| `--bg-surface`                   | `#11141B`                                                                               | panels                                                    |
| `--bg-elevated`                  | `#171B24`                                                                               | cards, popovers                                           |
| `--glass`                        | `rgba(23,27,36,0.6)` + `backdrop-blur(16px)` + 1px `rgba(255,255,255,0.08)` border | floating panels, command palette                           |
| `--primary`                      | `#7C5CFF` (violet)                                                                      | actions, focus, AI presence                               |
| `--accent`                       | `#22D3EE` (cyan)                                                                        | data/metrics accents                                      |
| `--success`                      | `#34D399`                                                                               | healthy, passed                                           |
| `--warning`                      | `#FBBF24`                                                                               | degraded, attention                                       |
| `--danger`                       | `#F87171`                                                                               | failures, destructive                                     |
| `--text-primary/secondary/muted` | `#F2F4F8` / `#9AA3B2` / `#5C6470`                                                       |                                                           |
| Chart series                     | follow the dataviz palette workflow (load the `dataviz` skill when building charts)     | consistent categorical/sequential ramps                   |

Light theme ships as a token swap; dark is default. AI-related glows use `--primary` at low alpha — used sparingly (chat presence, active plan step, streaming cursors).

### 2.2 Typography
- UI: **Inter** (variable). Data/code: **JetBrains Mono**.
- Scale: 12 / 13 / 14 (body) / 16 / 20 / 24 / 32. Numeric-tabular for metrics.

### 2.3 Spacing, Radius, Elevation
- 4px grid; radii 8 (controls), 12 (cards), 16 (floating panels).
- Elevation via layered shadows + border luminosity, not heavy drop shadows.

### 2.4 Motion Language (Framer Motion)

| Pattern             | Spec                                                                                                                         |
|---------------------|------------------------------------------------------------------------------------------------------------------------------|
| Panel/card entrance | opacity+y(8px), spring (stiffness 260, damping 24), stagger 30ms                                                             |
| Hover on cards      | scale 1.01 + border-glow; glass panels get a cursor-tracked specular highlight (CSS `radial-gradient` at pointer, GPU-cheap) |
| Chart updates       | new points slide in; axis rescale animated 250ms ease-out                                                                    |
| AI streaming        | blinking caret + progressive markdown; tool-use chips pulse while running                                                    |
| Status transitions  | color crossfade + icon morph (e.g., spinner → check)                                                                         |
| Page transitions    | shared-element continuity for cards → detail views                                                                           |
| Background          | slow (60s loop) gradient drift; pauses under `prefers-reduced-motion`                                                        |

Rules: 60fps budget — animate only `transform`/`opacity`; all motion respects `prefers-reduced-motion` (NFR-5); nothing blocks input.

## 3. Application Shell & Navigation

```
┌─────────────────────────────────────────────────────────────────────┐
│ Top bar: project switcher · global search (⌘K) · run/deploy status │
│          pills · quota meter · notifications · avatar               │
├────────┬─────────────────────────────────────────────┬──────────────┤
│ Rail   │              MAIN CANVAS                    │  AI PANEL    │
│ (icons)│  routed workspace views, splittable panes   │  (dockable,  │
│ Home   │                                             │   resizable, │
│ Data   │                                             │   collapsible│
│ Models │                                             │   to a pill) │
│ Train  │                                             │              │
│ Explain│                                             │              │
│ Registry                                             │              │
│ Deploy │                                             │              │
│ Docs   │                                             │              │
└────────┴─────────────────────────────────────────────┴──────────────┘
```

- **AI panel is omnipresent** — every view keeps the conversation docked right; it can expand to full-screen focus mode. Context chips show what the AI currently "sees" (active dataset, model, run).
- **Command palette (⌘K)**: navigate, run actions ("start training", "deploy v3"), and free-text — free-text routes to the AI.
- **Status pills** in the top bar show live runs/deployments globally; clicking jumps to them.

## 4. Key Screens

### 4.1 Home / Project Overview
Live cards: datasets, latest runs (sparkline of loss), registry, endpoints (health dot), recent activity, "suggested next steps" from the AI. Empty states always propose an AI action ("Describe what you want to build…").

### 4.2 Dataset Studio
- Left: dataset/version tree. Center: tabbed — **Overview** (auto stats + AI report with findings as severity-tagged chips), **Explore** (modality gallery/table with filters), **Visualize** (auto-chart grid; each chart expandable, exportable), **Splits**.
- Upload flow: drag-drop → chunked progress → "analyzing…" shimmer states → charts cascade in as jobs finish.

### 4.3 Model Builder
- Three synchronized tabs over one model: **Code** (Monaco, file tree, AI inline actions), **Visual** (React Flow canvas: typed ports, shape labels on edges, invalid-connection shake+explain, minimap), **Describe** (NL instruction box → plan + diff preview).
- Persistent footer: parameter count, FLOPs, estimated VRAM at batch size N.
- Learning mode: layer nodes get a "?" affordance → side panel explainer (math via KaTeX, cost, alternatives, PyTorch doc link) (FR-17).

### 4.4 Training Center
- Run list (left) + live run view: hero loss/metric chart (uPlot, streaming), grid of system gauges (GPU util, VRAM, throughput, LR, grad-norm), epoch progress bar with ETA, best-checkpoint card, early-stop counter, live log console (virtualized), events timeline.
- Divergence alert: red pulse banner + AI diagnosis card with "apply fix" (opens plan).
- Controls: pause / resume / stop with confirm on stop.

### 4.5 Experiments
- Table (TanStack) with column chooser, saved views, NL search box ("val_acc > 0.9 and lr < 1e-3").
- Compare drawer: overlaid curves, config diff (added/removed/changed highlighting), AI narrative panel.

### 4.6 Explainability
- Method picker → sample picker → result canvas (Grad-CAM overlays with opacity slider, SHAP bar/waterfall, attention head grid, embedding scatter with lasso select).

### 4.7 Registry & Deploy
- Registry: version timeline per model, stage badges, metrics table, promote/rollback with approval flow.
- Deploy console: endpoint cards (health, p95, RPS sparkline), build log viewer (streaming), blue/green cutover visual, key management, "Try it" request composer, drift report timeline with severity heat strip.

### 4.8 Conversation / Plan UI
- Messages stream with markdown/code/KaTeX; tool-use chips ("Reading dataset summary…") animate while running.
- **Plan card**: numbered steps, each with tool + args summary, per-step approve toggle, edit-args popover, Approve All / Reject. Executing plans show live per-step status (queued→running→done/failed) — this is the signature interaction of the product.
- Artifacts created by the AI (files, runs, deployments) render as linked entity cards inline.

## 5. Realtime & Data UX Rules

- WebSocket events patch TanStack Query caches; any visible entity updates within 2s of server state change (NFR-1).
- Optimistic UI for cheap mutations (rename, comment); job-backed actions show job progress inline.
- Charts: never re-render whole series on tick; append + windowed downsampling. Historical backfill via REST on mount/reconnect.
- Skeletons for first load; shimmer only where content is genuinely pending; never spinners > 400ms without progress text.

## 6. Accessibility (NFR-5)

- WCAG 2.1 AA contrast on all tokens (validated in CI via story snapshots).
- Full keyboard support: palette-first navigation, focus rings (`--primary` outline), roving tabindex in graphs/tables; React Flow canvas exposes list-view alternative.
- All charts get data-table fallbacks (screen-reader accessible) and text summaries.
- `prefers-reduced-motion`: all decorative motion disabled; functional transitions become instant fades.
- Live regions announce run status changes and AI completion.

## 7. Content Style

- Voice: expert, calm, encouraging; no exclamation marks in system copy.
- AI explanations adapt to learning mode (fuller) vs. standard (concise).
- Errors always: what happened → why (if known) → the next action (often "Ask AI to fix").
- Numbers: SI units, tabular figures, explicit units on every metric.
