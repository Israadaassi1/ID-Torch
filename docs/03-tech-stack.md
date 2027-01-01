# ID-Torch — Technology Stack

> **Design document, written 2026-07-12.** It describes the target, not what is built. For what is built today see [ARCHITECTURE.md](../ARCHITECTURE.md) and [STATUS.md](STATUS.md).
>
> **Listed below but not in the code today:** shadcn/ui, React Flow, Recharts, uPlot, TanStack Table, react-hook-form, Zod, Shiki, authlib, testcontainers, the SDK Tool Runner, server-side compaction, torchaudio, timm, transformers, datasets, torchmetrics, umap-learn, evidently, TensorRT, pyarrow, Turborepo, pre-commit, husky, `apps/workers`, `packages/studio-sdk`, `packages/ui`, `templates/`. PyTorch is the CPU-only build. Redis is not used as a Celery result backend, and `run_metrics` is not partitioned.

| Field    | Value                                                                                         |
|----------|-----------------------------------------------------------------------------------------------|
| Document | Tech Stack                                                                                    |
| Version  | 1.0                                                                                           |
| Date     | 2026-07-12                                                                                    |
| Rule     | Versions below are minimums pinned at project start; upgrade deliberately, never silently.    |
| Related  | [02-architecture.md](02-architecture.md), [10-devops-deployment.md](10-devops-deployment.md)  |

---

## 1. Frontend

| Concern                           | Choice                                 | Version     | Rationale |
|-----------------------------------|----------------------------------------|-------------|---|
| Framework                         | **Next.js (App Router)** + React       | 16.x / 19.x | Streaming SSR for landing/auth, SPA workspace, best-in-class DX |
| Language                          | TypeScript (strict)                    | 5.x         | Type safety end-to-end |
| Styling                           | Tailwind CSS                           | 4.x         | Utility-first, design tokens via CSS variables |
| Component base                    | shadcn/ui (Radix primitives)           | latest      | Accessible primitives, fully ownable code |
| Motion | Framer Motion (`motion`) | 12.x                                   | The UX spec demands pervasive, performant animation |
| Server state                      | TanStack Query                         | 5.x         | Cache + WS-driven invalidation pattern (see architecture §2.1) |
| Client state                      | Zustand                                | 5.x         | Simple stores for layout/selection/editor state |
| Code editor                       | Monaco Editor (`@monaco-editor/react`) | latest      | VS Code-grade editing, diagnostics markers |
| Visual builder                    | React Flow (`@xyflow/react`)           | 12.x        | Node graph editing for the model IR |
| Charts                            | Recharts for standard charts; **uPlot** for high-frequency training curves | latest | Recharts = DX; uPlot = 60fps streaming of thousands of points |
| Tables                            | TanStack Table                         | 8.x         | Experiment/dataset grids |
| Forms/validation                  | react-hook-form + Zod                  | latest      | Shared schema validation with API types |
| Markdown/LaTeX                    | react-markdown + KaTeX + Shiki         | latest      | AI output, learning-mode math, code highlighting |
| API client                        | openapi-typescript + openapi-fetch     | latest      | Types generated from FastAPI OpenAPI schema — single source of truth |
| Testing                           | Vitest + React Testing Library + Playwright | latest | Unit / component / E2E |
| Lint/format                       | ESLint 9 (flat config) + Prettier      | latest      | |

## 2. Backend (Core API + Realtime Gateway)

| Concern             | Choice                                                      | Version | Rationale                                  |
|---------------------|-------------------------------------------------------------|---------|--------------------------------------------|
| Language            | Python                                                      | 3.12    | Shared with ML workers                     |
| Framework           | **FastAPI**                                                 | 0.115+  | Async, Pydantic-native, OpenAPI generation |
| Server              | uvicorn (uvloop)                                            | latest  |                                            |
| Validation/settings | Pydantic v2 + pydantic-settings                             | 2.x     |                                            |
| ORM                 | SQLAlchemy 2.0 (async) + Alembic                            | 2.x     | Mature, typed, async                       |
| AuthN               | JWT via `pyjwt`, `argon2-cffi` hashing, OAuth through `httpx` | latest  |                                            |
| Jobs                | **Celery**                                                  | 5.x     | Queue-per-fleet worker model               |
| Realtime            | FastAPI WebSockets + Redis pub/sub (`redis-py` asyncio)     | latest  |                                            |
| HTTP client         | httpx                                                       | latest  |                                            |
| Lint/type           | ruff + mypy (strict on new code)                            | latest  |                                            |
| Testing             | pytest + pytest-asyncio + testcontainers                    | latest  |                                            |

## 3. AI Layer

| Concern            | Choice                                                                         | Notes                                                                                                                                                       |
|--------------------|--------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Provider/SDK       | **Anthropic Claude API**, official `anthropic` Python SDK                      | Called only server-side; provider abstraction seam kept thin (one client module)                                                                            |
| Primary agent model| `claude-opus-4-8`                                                              | Planning, code generation, debugging, experiment analysis. 1M context, adaptive thinking                                                                    |
| Lightweight tasks  | `claude-haiku-4-5` (configurable)                                              | Title generation, short classifications, notification copy — never for codegen or plans                                                                     |
| Thinking           | `thinking: {"type": "adaptive"}`                                               | Adaptive thinking; control depth with `output_config.effort` (`high` default; `xhigh` for hard codegen/debug) — never `budget_tokens` (removed on Opus 4.8) |
| Agent loop         | SDK **Tool Runner** (`client.beta.messages.tool_runner` with `@beta_tool`)     | Per-turn hooks give us the plan-approval gate and result interception without a hand-rolled loop                                                            |
| Streaming          | Always (`messages.stream` / streaming runner)                                  | First-token latency + timeout safety                                                                                                                        |
| Structured outputs | `client.messages.parse` with Pydantic schemas                                  | Plans, dataset reports, diagnoses are schema-validated                                                                                                      |
| Prompt caching     | `cache_control` breakpoints on stable system prompt + tool defs                | Volatile project context injected late in the message list; verify via `usage.cache_read_input_tokens`                                                      |
| Long conversations | Server-side compaction (beta `compact-2026-01-12`)                             | Preserve compaction blocks in stored history (FR-2.8)                                                                                                       |
| Cost control       | Token accounting per request → `ai_usage` table; per-user daily quotas (NFR-7) | `count_tokens` for pre-flight checks on large contexts                                                                                                      |

Reference pricing (planning input): Opus 4.8 $5/$25 per MTok in/out; Haiku 4.5 $1/$5. Cache reads ≈ 0.1× input price.

## 4. ML / Workers

| Concern              | Choice                                                                                                | Version          |
|----------------------|-------------------------------------------------------------------------------------------------------|------------------|
| Framework            | PyTorch (+ torchvision, torchaudio)                                                                   | ≥ 2.4, CUDA 12.x |
| Pretrained           | timm, Hugging Face `transformers` + `datasets`                                                        | latest           |
| Metrics              | torchmetrics                                                                                          | latest           |
| Tabular/analysis     | pandas, pyarrow, scikit-learn                                                                         | latest           |
| HPO                  | **Optuna** (TPE, ASHA pruner)                                                                         | 4.x              |
| Explainability       | captum (Grad-CAM, saliency), shap                                                                     | latest           |
| Embedding projection | umap-learn, scikit-learn t-SNE                                                                        | latest           |
| Drift                | evidently                                                                                             | latest           |
| Export               | torch.onnx + onnxruntime (parity checks), TorchScript, TensorRT (optional), TorchServe config bundles | latest           |
| Data profiling       | custom profilers per modality (built on pandas/PIL/torchaudio)                                        | —                |

## 5. Data & Infrastructure

| Concern                  | Choice                                                          | Version| Notes                                                                        |
|--------------------------|-----------------------------------------------------------------|--------|------------------------------------------------------------------------------|
| Primary DB               | **PostgreSQL**                                                  | 16     | `run_metrics` partitioned by run created-month                               |
| Cache / queues / pub-sub | **Redis**                                                       | 7.x    | Celery broker + result backend, WS fanout, rate limits                       |
| Object storage           | **MinIO** (S3 API)                                              | latest | Datasets, checkpoints, artifacts, prediction logs; swap for real S3 in cloud |
| Containers               | Docker + Compose (dev), image builds via BuildKit/kaniko        | latest |                                                                              |
| Sandbox hardening        | gVisor `runsc` where host allows; strict Docker flags otherwise | —      | See [08-security.md](08-security.md)                                         |
| Reverse proxy            | nginx                                                           | latest | TLS, routing, serving-plane routes                                           |
| Metrics/monitoring       | Prometheus + Grafana                                            | latest |                                                                              |
| Tracing                  | OpenTelemetry → Tempo/Jaeger                                    | latest |                                                                              |
| Errors                   | Sentry (frontend + backend)                                     | latest |                                                                              |
| Email                    | SMTP abstraction (dev: Mailpit; prod: SES/Resend)               | —      |                                                                              |

## 6. Repository & Tooling

```
pytorch-studio-ai/            # monorepo
├─ apps/
│  ├─ web/                    # Next.js frontend
│  ├─ api/                    # FastAPI core API + realtime gateway
│  └─ workers/                # Celery workers (training / analysis / build)
├─ packages/
│  ├─ studio-sdk/             # Python shim injected into sandboxes (metrics emit, checkpoint helpers)
│  ├─ ir/                     # model IR schema + code⇄IR converters (Python)
│  └─ ui/                     # shared React components/design tokens (if split needed)
├─ templates/                 # codegen + inference-server + Dockerfile templates
├─ infra/                     # compose files, nginx, prometheus, grafana provisioning
├─ docs/                      # ← this documentation set
└─ .github/workflows/         # CI
```

| Concern            | Choice                                                   |
|--------------------|----------------------------------------------------------|
| JS package manager | pnpm (workspaces)                                        |
| Python env         | uv (lockfiles per app/package)                           |
| Task runner        | Turborepo (JS) + Makefile/justfile (cross-cutting)       |
| CI/CD              | GitHub Actions                                           |
| Pre-commit         | ruff, mypy, eslint, prettier, tsc via pre-commit + husky |
| Secrets (dev)      | `.env` files (gitignored) + `.env.example`               |

## 7. Explicitly Rejected Alternatives

| Rejected                       | In favor of                    | Reason                                                                   |
|--------------------------------|--------------------------------|--------------------------------------------------------------------------|
| Node/NestJS backend            | FastAPI                        | ML ecosystem is Python; one language across API and workers              |
| Microservices day one          | Modular monolith               | Team velocity; extraction paths documented in ADRs                       |
| MLflow/W&B as embedded tracker | Own schema                     | Experiment intelligence needs deep, queryable integration with the agent |
| Kubernetes for v1.0            | Docker Compose + systemd hosts | Operational simplicity; K8s is the documented scale-up path              |
| GraphQL                        | REST + WS events               | OpenAPI codegen gives type safety with less complexity                   |
| InfluxDB/Timescale for metrics | Partitioned Postgres           | One fewer system at v1.0 scale (ADR-5)                                   |
