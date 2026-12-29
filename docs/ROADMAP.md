# ID-Torch — Detailed Project Building Roadmap

> **The original build plan, written 2026-07-12.** Work packages and exit criteria are plans, not a record of what exists. See [STATUS.md](STATUS.md) and [11-remaining-roadmap.md](11-remaining-roadmap.md).

| Field | Value |
|---|---|
| Document | Build Roadmap (v1.0) |
| Version | 1.0 |
| Date | 2026-07-12 |
| Planning unit | Phases → milestones → work packages. Effort in **dev-weeks** (1 focused developer). Phases 1–4 are the critical path; several later phases can run in parallel with a second contributor. |
| Traceability | Each work package lists the [SRS](01-srs.md) IDs it delivers. |

---

## Phase Map

```
P0 Foundations ─► P1 Core Platform ─► P2 Datasets ─► P3 Models & Codegen ─► P4 Training ─► P5 Agent v1
                                                                                 │
             ┌───────────────────────────────────────────────────────────────────┤
             ▼                    ▼                     ▼                        ▼
      P6 Experiments        P7 Registry+Deploy    P8 XAI+HPO             P9 Monitoring
             └───────────────────┬─────────────────────┴───────────────────┬────┘
                                 ▼                                         ▼
                        P10 Collab+Docs+Learning                   P11 Hardening & Launch
```

Rough calendar (1–2 devs): P0–P5 ≈ months 1–5 (the vertical slice), P6–P10 ≈ months 5–9, P11 ≈ month 10. Adjust to team size; dependencies below are what matter.

**Guiding rule: reach the "magic demo" as early as possible** — type "build a CNN for this dataset", approve a plan, watch it train live. That is the P5 exit demo; everything before it is scoped to serve it.

---

## Phase 0 — Foundations (≈ 2 dev-weeks)

**Goal:** a contributor can clone, `make up`, and see a hello-world web+api+worker stack with CI green.

| # | Work package | Details | Delivers |
|---|---|---|---|
| 0.1 | Monorepo scaffold | pnpm workspaces + uv projects, Turborepo, layout per [03-tech-stack.md](03-tech-stack.md) §6 | NFR-8 |
| 0.2 | Docker Compose dev stack | Postgres, Redis, MinIO, Mailpit, api, web, worker-cpu; `make up/test` | — |
| 0.3 | FastAPI skeleton | settings, health endpoint, SQLAlchemy async + Alembic wiring, structured logging, error envelope | NFR-6 |
| 0.4 | Next.js skeleton | App Router, Tailwind v4, shadcn/ui init, design tokens from [07-ui-ux-spec.md](07-ui-ux-spec.md) §2, base layout shell | — |
| 0.5 | CI pipelines | pr.yaml + main.yaml per [10-devops-deployment.md](10-devops-deployment.md) §2; pre-commit hooks | NFR-8 |
| 0.6 | OpenAPI→TS codegen loop | generated client + contract-diff check | NFR-8 |

**Exit criteria:** fresh clone → `make up` < 10 min; CI green; typed API call from web to api works.

---

## Phase 1 — Core Platform: Auth, Projects, Jobs, Realtime (≈ 4 dev-weeks)

**Goal:** multi-user projects with RBAC, a working job system, and the realtime event backbone — the chassis everything else bolts onto.

| # | Work package | Details | Delivers |
|---|---|---|---|
| 1.1 | Auth | register/login, argon2id, JWT + rotating refresh, OAuth GitHub+Google, API keys | FR-1.1, 1.2, 1.5 |
| 1.2 | Projects & RBAC | CRUD, members, invitations, role dependency enforced on all routes, RBAC matrix tests | FR-1.3, 1.4 |
| 1.3 | Jobs module | Celery queues (`training`/`analysis`/`build`), `jobs` table, idempotent handler pattern, progress reporting, cancel | NFR-3 |
| 1.4 | Domain events + realtime gateway | event bus → Redis pub/sub → WS gateway, ticket auth, channel authz, client WS manager + TanStack cache-patch pattern | NFR-1/2, arch §2.3 |
| 1.5 | Object storage service | presigned upload/download, bucket layout, quota accounting hooks | NFR-7 |
| 1.6 | App shell UI | top bar, rail, panel layout, command palette skeleton, activity feed, notifications | UX §3 |
| 1.7 | Audit log + rate limiting | privileged-action audit, Redis token bucket | NFR-4 |

**Exit criteria:** two users in one project see each other's actions live (activity feed via WS); RBAC matrix tests pass; a dummy job runs on a worker with live progress in the UI.

---

## Phase 2 — Dataset Studio (≈ 5 dev-weeks)

**Goal:** upload → automatic analysis → AI report → visual understanding.

| # | Work package | Details | Delivers |
|---|---|---|---|
| 2.1 | Upload pipeline | chunked resumable uploads (presigned parts), zip handling with safety checks, dataset/version records | FR-3.1, 3.7 |
| 2.2 | Ingest & schema inference | modality detection, schema/dtype inference, sample counting; HF/torchvision/URL sources | FR-3.2 |
| 2.3 | Profilers | per-modality analysis jobs: stats, missing, imbalance, duplicates (hash + perceptual for images), corruption, leakage heuristics | FR-3.3, 3.4 |
| 2.4 | Visualization precompute | chart payloads to object storage (distributions, correlations, image galleries, text/audio stats); embedding projection job (deferred to 8.x if tight) | FR-4.1, 4.2 |
| 2.5 | AI dataset report | Opus pipeline → `DatasetReport` schema → report_md + findings chips (first `llm_client` usage — build the client + prompt caching here) | FR-3.5 |
| 2.6 | Splits | named versioned splits, deterministic seeds, manifest generation | FR-3.6 |
| 2.7 | Dataset Studio UI | overview/explore/visualize/splits tabs, upload flow with progressive states, chart grid + PNG export | FR-4.3, UX §4.2 |

**Exit criteria:** 1 GB image dataset uploads, analyzes < 60s (NFR-1), report + charts render; findings include a seeded leakage case.

---

## Phase 3 — Model Builder & Code Generation (≈ 6 dev-weeks)

**Goal:** tri-modal authoring on a canonical IR, with production-quality codegen.

| # | Work package | Details | Delivers |
|---|---|---|---|
| 3.1 | Model IR package (`packages/ir`) | typed graph schema (Appendix A layer set), validation, shape inference, param/FLOP counting | FR-5.4, 5.5 |
| 3.2 | IR → code renderer | deterministic, idiomatic PyTorch module rendering + config | FR-5.4 |
| 3.3 | Code → IR extractor | AST-based extraction for supported layers; graceful opaque-node fallback for custom code | FR-5.4 |
| 3.4 | Code editor | Monaco integration, file tree, save→parse→version loop, diagnostics markers | FR-5.1 |
| 3.5 | Visual builder | React Flow canvas, typed ports, shape labels, invalid-connection UX, template blocks | FR-5.2 |
| 3.6 | Template gallery | 7 task templates wired to IR + codegen | FR-5.6 |
| 3.7 | Full-project codegen | Claude generation of `train.py`/`dataset.py`/tests/etc. conditioned on dataset+hardware; sandbox lint+test gate before "ready" | FR-6.1–6.4 |
| 3.8 | Sandbox v1 | hardened container execution for codegen tests (network-none, caps, limits) — the security-critical build | NFR-4, security §3 |

**Exit criteria:** round-trip code⇄diagram on all templates; codegen for image-classification passes its own tests in the sandbox; shape report matches manual calculation on 3 reference nets.

---

## Phase 4 — Training Center (≈ 6 dev-weeks)

**Goal:** the live training experience.

| # | Work package | Details | Delivers |
|---|---|---|---|
| 4.1 | GPU worker + sandbox training | training job lifecycle, dataset mounts, `studio_sdk` metrics socket, checkpoint upload | FR-7.1 |
| 4.2 | Metrics pipeline | 1 Hz batching → partitioned `run_metrics` + Redis fanout; downsampled REST backfill | FR-7.2, NFR-1 |
| 4.3 | Run controls | pause (checkpoint+suspend) / resume / stop state machine | FR-7.3 |
| 4.4 | Log streaming | stdout/stderr capture → DB + WS, virtualized console | FR-7.5 |
| 4.5 | Divergence watchdog | rule-based detectors + AI diagnosis post | FR-7.4 |
| 4.6 | AI Debugger | failure capture → error-class classifier → Opus `Diagnosis` → run page card; seeded-failure corpus | FR-9.1–9.3 |
| 4.7 | Training Center UI | uPlot streaming charts, system gauges, ETA, best-checkpoint card, controls, alerts | UX §4.4 |
| 4.8 | Single-node DDP | multi-GPU launch option | FR-7.6 |

**Exit criteria:** train a template model on uploaded data end-to-end with <2s telemetry latency; kill/OOM/NaN scenarios each produce a correct diagnosis; pause→resume continues the curve seamlessly.

---

## Phase 5 — AI Agent v1: Conversation, Plans, Orchestration (≈ 5 dev-weeks)

**Goal:** the product's soul — "describe it, approve it, watch it happen." (llm_client exists since 2.5; this phase builds the agentic loop.)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 5.1 | Conversations | persistent history, message storage (content blocks verbatim), compaction | FR-2.1, 2.8 |
| 5.2 | Tool registry | typed read-only + mutating tools per [06-ai-agent-spec.md](06-ai-agent-spec.md) §5 | FR-2.5 |
| 5.3 | Plan state machine | plan/step tables, approval endpoints, step editing, auto-approve mode, execution engine with per-step events | FR-2.3, 2.6 |
| 5.4 | Tool-runner orchestrator | mutating-tool interception, turn limits, interrupts, streaming to `conv:{id}` | FR-2.4 |
| 5.5 | Context builder | project digests with Redis caching + event invalidation | FR-2.2 |
| 5.6 | Chat + plan UI | streaming markdown, tool chips, plan card with per-step approval, inline entity cards | UX §4.8 |
| 5.7 | AI eval harness v1 | recorded-cassette CI mode + nightly live planning/codegen/debugger suites | testing §5 |
| 5.8 | Grounding + guardrails | untrusted-data framing, scope guards, secret-pattern scanning, token quotas | FR-2.7, NFR-7, security §5 |

**Exit criteria — THE DEMO:** "Build a CNN that classifies these images" → plan → approve → files+diagram appear → training launches → live curves → "why is val accuracy flat?" answered from real metrics. Plan approval rate and codegen pass rate measured by the harness.

---

## Phase 6 — Experiment Intelligence (≈ 3 dev-weeks)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 6.1 | Run provenance | code snapshot hashing, env capture, one-click reproduce | FR-8.1, 8.5 |
| 6.2 | Comparison engine | config diff, overlaid curves, metric deltas | FR-8.2 |
| 6.3 | AI narratives | `ComparisonNarrative` pipeline, overfitting detection, significance when ≥3 seeds | FR-8.3 |
| 6.4 | NL experiment search | `NLQuery` translation + execution | FR-8.4 |
| 6.5 | Experiments UI | table, saved views, compare drawer | UX §4.5 |

**Exit criteria:** compare 3 runs → narrative names the true changed hyperparameter; NL search suite ≥90%.

---

## Phase 7 — Registry & Deployment Center (≈ 5 dev-weeks)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 7.1 | Registry | immutable versions, signatures, stages, downloads, rollback of `production` label | FR-12.1–12.4 |
| 7.2 | Export pipeline | TorchScript + ONNX with parity validation; TensorRT (GPU target); TorchServe bundle | FR-13.2 |
| 7.3 | Inference server template | generated FastAPI server: `/predict`, `/health`, `/metadata`, OpenAPI, input validation from signature | FR-13.3 |
| 7.4 | Build worker | image build (kaniko/BuildKit), smoke test, internal registry push | FR-13.1 |
| 7.5 | Serving plane | per-endpoint containers, nginx dynamic routing, blue/green + instant rollback, endpoint keys + rate limits | FR-13.4, 13.5 |
| 7.6 | Self-host bundle | downloadable zip | FR-13.6 |
| 7.7 | Deploy console UI | endpoint cards, build logs, cutover visual, "Try it" composer | UX §4.7 |

**Exit criteria:** registry→healthy endpoint < 10 min for a ResNet-class model; parity test green; rollback < 30s; smoke-failed builds never receive traffic.

---

## Phase 8 — HPO & Explainable AI (≈ 4 dev-weeks, parallelizable with P7)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 8.1 | HPO engine | Optuna studies, TPE/random/grid, ASHA/median pruning, trials-as-runs | FR-10.1, 10.2 |
| 8.2 | AI-proposed search spaces | objective → search space + budget | FR-10.1 |
| 8.3 | Study dashboard + summary | parallel coords, importances, AI recommendation, promote-best | FR-10.3, 10.4 |
| 8.4 | Vision XAI | Grad-CAM/++, saliency, activation maps (captum) | FR-11.1 |
| 8.5 | Tabular/text XAI | SHAP global+local, permutation importance, attention viz | FR-11.2, 11.3 |
| 8.6 | Embedding explorer + prediction inspector | projection jobs, scatter UI, confidence view | FR-11.4, 11.5 |

**Exit criteria:** HPO on the demo task beats the default config; Grad-CAM overlays render for any registered vision model.

---

## Phase 9 — Production Monitoring (≈ 3 dev-weeks)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 9.1 | Serving telemetry | Prometheus scrape → rollups → endpoint dashboards | FR-14.1 |
| 9.2 | Prediction logging | sampled parquet logs + feature stats | FR-14.2 |
| 9.3 | Drift jobs | scheduled evidently checks (PSI/KS), prediction drift, data quality | FR-14.3 |
| 9.4 | Alerting | rules, in-app inbox + email, AI explanation + recommendation per alert | FR-14.4 |

**Exit criteria:** injected drift on a demo endpoint produces a correct alert with a sensible AI recommendation within one scheduled cycle.

---

## Phase 10 — Collaboration, Docs Generator, Learning Mode (≈ 4 dev-weeks, parallelizable)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 10.1 | Comments & threads | run/model/dataset/code-line anchored, resolve | FR-16.2 |
| 10.2 | Approvals & presence | production-promotion approval flow, presence indicators | FR-16.4, 16.6 |
| 10.3 | AI team features | thread/activity summarization, action items | FR-16.5 |
| 10.4 | Docs generator | readme/model card/experiment report/deploy guide/API ref pipelines, pinning, md+PDF export | FR-15.1–15.3 |
| 10.5 | Learning mode | curated explainer content for the IR layer set, AI fallback explainers, clickable layers, pedagogy prompt switch | FR-17.1–17.3 |

**Exit criteria:** a project with 2 runs and 1 deployment generates a complete, accurate README + model card; every template layer opens a correct explainer.

---

## Phase 11 — Hardening, Performance & Launch (≈ 4 dev-weeks)

| # | Work package | Details | Delivers |
|---|---|---|---|
| 11.1 | Security pass | sandbox escape corpus, ZAP scan, RBAC re-audit, key-rotation drill, pen-test fixes | NFR-4, security §10 |
| 11.2 | Performance pass | k6/Locust budgets, WS fanout at target, frontend Lighthouse + FPS budgets, DB partition health | NFR-1, NFR-2 |
| 11.3 | Reliability drills | worker-loss resume, DB failover, Anthropic-outage degrade mode, backup restore rehearsal | NFR-3 |
| 11.4 | Production infra | Ansible provisioning, staging→prod pipelines, observability dashboards+alerts, runbooks | devops doc |
| 11.5 | Polish sweep | motion/a11y audit (reduced-motion, keyboard, contrast), empty states, onboarding tour, quota UX | NFR-5 |
| 11.6 | Beta program | 10–20 external users on staging→prod, success-metric instrumentation ([00-product-vision.md](00-product-vision.md) §8), triage loop | — |

**Exit criteria = launch gates:** release checklist ([09-testing-strategy.md](09-testing-strategy.md) §8) green; vision success metrics instrumented; beta cohort completes the idea→deploy journey unassisted.

---

## Post-v1.0 Backlog (explicitly deferred)

Kubernetes serving/training, multi-node training, real-time collaborative editing (CRDT), dataset labeling integrations, plugin/tool marketplace, on-prem distribution, mobile-responsive training monitor, fine-tuning-as-a-service for LLMs, billing/subscription system, embedding-based semantic search over all project text.

## Risk Register (top 5)

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Code⇄IR sync proves brittle beyond templates | High | High | Opaque-node fallback is first-class (FR-5.4); templates guaranteed, arbitrary code best-effort; invest in extractor test corpus early (P3.3) |
| Sandbox security flaw | Medium | Critical | gVisor + no-network + escape-test corpus from P3.8 onward; external review in P11.1 |
| AI cost blowout | Medium | High | Prompt caching + context budgets + quotas from day one (P2.5/P5.8); spend dashboards |
| Agent quality below "magic" bar | Medium | High | Eval harness from P5.7, measured plan-approval/codegen-pass rates; prompt iteration is a tracked workstream, not ad hoc |
| Scope creep across 17 pillar features | High | High | Phase exit criteria are binding; anything not in an exit criterion goes to the backlog |
