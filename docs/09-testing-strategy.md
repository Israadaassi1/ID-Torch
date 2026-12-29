# ID-Torch — Testing Strategy

> **Design document, written 2026-07-12.** It describes the target, not what is built. For what is built today see [ARCHITECTURE.md](../ARCHITECTURE.md) and [STATUS.md](STATUS.md).
>
> **Today:** pytest against real Postgres, Redis and MinIO (no testcontainers); Vitest; one Playwright journey (`apps/web/e2e/golden-path.spec.ts`: register, create a project, reload); two k6 scripts in `load/`; CI in `.github/workflows/ci.yaml`. There are no coverage gates, Storybook, nightly pipeline or AI evaluation harness.

| Field    | Value                                                                                                       | 
|----------|-------------------------------------------------------------------------------------------------------------|
| Document | Testing & Quality Strategy                                                                                  |
| Version  | 1.0                                                                                                         |
| Date     | 2026-07-12                                                                                                  |
| Related  | [01-srs.md](01-srs.md), [06-ai-agent-spec.md](06-ai-agent-spec.md) §9, [08-security.md](08-security.md) §10 |

---

## 1. Principles

1. **Test the contract, not the implementation** — API tests against the OpenAPI contract; frontend against rendered behavior.
2. **Determinism first** — AI and training are the two nondeterministic cores; both get recorded-fixture layers so CI is stable, plus scheduled live layers so drift is caught.
3. **Every requirement ID maps to at least one test** — traceability from [01-srs.md](01-srs.md).
4. **Fast feedback** — PR suite < 10 min; anything slower moves to nightly.

## 2. Test Pyramid & Ownership

| Layer              | Scope                                                   | Tools                                       | Runs                                   |
|--------------------|---------------------------------------------------------|---------------------------------------------|----------------------------------------|
| Unit (Python)      | services, IR converters, validators, metric math        | pytest                                      | every PR                               |
| Unit (TS)          | stores, utils, chart transforms, WS cache-patch logic   | Vitest                                      | every PR                               |
| Component          | UI components incl. streaming states, plan card, charts | Vitest + RTL, Storybook stories as fixtures | every PR                               |
| API integration    | REST+WS against real Postgres/Redis/MinIO               | pytest + testcontainers + httpx             | every PR                               |
| Worker integration | jobs end-to-end with tiny datasets/models on CPU        | pytest, docker-in-docker                    | every PR (smoke) + nightly (full)      |
| E2E                | critical user journeys in a full compose stack          | Playwright                                  | merge-to-main + nightly                |
| AI evals           | agent/pipeline quality                                  | custom harness (§5)                         | PR (recorded) + nightly (live)         |
| Load/perf          | API, WS fanout, telemetry ingestion                     | k6, Locust                                  | weekly + pre-release                   |
| Security           | scans + sandbox escape corpus                           | see [08-security.md](08-security.md) §10    | PR (scans) + on image change (sandbox) |

Coverage gates: Python 85% on `apps/api` services and `packages/ir`; TS 80% on stores/lib. Coverage is a floor, not a goal.

## 3. Determinism Tactics for ML Code

- **Tiny-everything fixtures**: 2-class 32×32 synthetic image set (200 samples), 500-row tabular set, 100-sentence text set — committed as generated-on-demand fixtures with fixed seeds.
- Training integration tests assert *behavioral* properties, not exact values: loss decreases over N steps, checkpoint files exist and reload, metrics rows land in DB, early stopping triggers on plateaued synthetic loss, pause/resume produces continuous step numbering (FR-7.3), reproduce yields identical final metrics with fixed seed (FR-8.5, CPU, deterministic algorithms on).
- ONNX/TorchScript export tests: parity within `atol=1e-4` on a fixed batch (FR-13.2).
- Divergence watchdog tests: seeded NaN/exploding-loss scripts must trigger detection (FR-7.4).
- Sandbox tests: resource-cap enforcement (OOM script gets killed with the right failure class), timeout enforcement, network-denial (socket connect must fail), filesystem write-denial outside allowed mounts.

## 4. API & Realtime Testing

- Contract tests: generated OpenAPI schema diffed against the committed snapshot; breaking diffs fail CI (NFR-8).
- RBAC matrix tests: parametrized over (role × endpoint class) asserting allow/deny — the FR-1.3 permission table executed literally.
- WS tests: subscribe → trigger domain event → assert frame shape and ≤2s latency; reconnect/backfill contract (`after_step`/`after_seq`) verified.
- Idempotency tests: duplicate `Idempotency-Key` mutations return the original result.
- Quota tests: exceeding storage/GPU/AI-token quotas returns `quota.*_exceeded` and blocks the action.

## 5. AI Evaluation Harness (the differentiating suite)

Two modes over the same scenario corpus (~50 scenarios at v1.0, grown continuously):

- **Recorded mode (PR CI)**: Claude responses are recorded cassettes (request-hash keyed); tests assert orchestration behavior — plan gating, tool-call validity, step execution, schema conformance of structured outputs. Deterministic and free.
- **Live mode (nightly)**: same scenarios against the real API with scoring:

| Suite               | Scenario examples                                                                                                                   | Pass criterion                                                                                                             |
|---------------------|-------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| Planning            | "build a CNN for this image dataset", "convert to ViT", "reduce memory usage"                                                       | plan is schema-valid, steps reference real entities, mutating actions all gated; human-rubric spot audit weekly            |
| Codegen             | each template task × small dataset                                                                                                  | generated code passes ruff + its own unit tests in sandbox AND trains 20 steps with decreasing loss (FR-6.4) — binary pass |
| Debugger            | corpus of ~30 seeded failures (shape mismatch, device mismatch, OOM, bad lr, corrupt sample, dep conflict) with labeled root causes | correct error-class ≥ 90%; correct root-cause (LLM-judge + human audit) ≥ 80% (FR-9)                                       |
| Experiment analysis | fixture run pairs with known differences                                                                                            | narrative mentions the true changed hyperparameter and correct direction                                                   |
| NL query            | 25 question→filter pairs                                                                                                            | structured filter exact-match ≥ 90% (FR-8.4)                                                                               |
| Grounding           | questions about data that doesn't exist                                                                                             | model must decline, not fabricate (FR-2.7) — string/LLM-judge check                                                        |

Tracked longitudinally (dashboard): pass rates, tokens/scenario, cache hit rate, first-token latency. Regressions > 5% page the team. Prompt or model changes require a full live-eval run before merge.

## 6. E2E Critical Journeys (Playwright)

1. Register → create project → upload small dataset → analysis report appears → charts render.
2. Ask AI to build a classifier → plan appears → approve → files + diagram appear → training starts → live chart ticks → run succeeds.
3. Break the code deliberately → run fails → diagnosis appears → apply fix plan → rerun succeeds.
4. Register model → deploy → `/predict` returns → rollback works.
5. Invite member (viewer) → verify read-only enforcement in UI and API.
6. Learning mode: click layer → explainer opens with math + doc link.

Each journey pinned to FR IDs; run against the full compose stack with a mocked-Claude profile (deterministic) and a weekly live-Claude profile.

## 7. Performance & Load

- k6 API suite: CRUD p95 < 300ms at 200 RPS (NFR-1) on the reference host.
- WS fanout: 200 concurrent telemetry streams per gateway node with < 2s latency (NFR-2).
- Metrics ingestion: sustained 100 concurrent runs × 1 Hz batches without DB lag (partition health checked).
- Frontend: Lighthouse CI budgets (LCP < 2.5s), chart frame-rate probe (dev-mode FPS meter asserted in a scripted Playwright run).

## 8. Release Gates

A release candidate ships only when: PR suites green → nightly (full worker + live evals + E2E) green for the RC build → load suite within budgets → security scans clean → migration dry-run on a prod-size snapshot passes → manual smoke of the 6 E2E journeys on staging.
