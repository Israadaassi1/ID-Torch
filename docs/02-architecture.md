# ID-Torch — System Architecture

> **Design document, written 2026-07-12.** It describes the target, not what is built. For what is built today see [ARCHITECTURE.md](../ARCHITECTURE.md) and [STATUS.md](STATUS.md). Not built: per-endpoint serving containers, GPU worker fleets, the `studio_sdk` metrics socket, an nginx gateway in development.

| Field | Value |
|---|---|
| Document | Architecture |
| Version | 1.0 |
| Date | 2026-07-12 |
| Related | [01-srs.md](01-srs.md), [03-tech-stack.md](03-tech-stack.md), [04-data-model.md](04-data-model.md), [05-api-spec.md](05-api-spec.md), [06-ai-agent-spec.md](06-ai-agent-spec.md), [08-security.md](08-security.md) |

---

## 1. Architecture at a Glance

Modular monolith API + specialized workers. Not microservices in v1.0 — one deployable FastAPI app with strictly separated internal modules, plus independently scalable worker fleets. This maximizes iteration speed while keeping clean seams for later extraction.

```
┌────────────────────────────────────────────────────────────────────────┐
│                              BROWSER (Next.js SPA)                     │
│  Workspace · Chat · Editor · Visual Builder · Charts · Deploy console  │
└───────────────┬───────────────────────────────┬────────────────────────┘
                │ HTTPS (REST /api/v1)          │ WSS (/ws)
                ▼                               ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      API GATEWAY / LOAD BALANCER (nginx)               │
└───────────────┬───────────────────────────────┬────────────────────────┘
                ▼                               ▼
┌──────────────────────────────┐   ┌───────────────────────────────────┐
│        CORE API (FastAPI)    │   │      REALTIME GATEWAY (FastAPI)   │
│  auth · projects · datasets  │   │  WebSocket fanout of events from  │
│  models · runs · registry    │◄──┤  Redis pub/sub channels           │
│  deployments · docs · collab │   └───────────────────────────────────┘
│  agent orchestrator (AI)     │
└───────┬──────────┬───────────┘
        │          │ enqueue jobs (Celery)
        ▼          ▼
┌───────────┐  ┌─────────────────────────────────────────────────────────┐
│ PostgreSQL│  │                    WORKER FLEETS                        │
│  (state)  │  │  ┌───────────────┐ ┌────────────┐ ┌──────────────────┐  │
├───────────┤  │  │ TRAINING       │ │ ANALYSIS   │ │ BUILD/EXPORT     │  │
│  Redis    │  │  │ (GPU, sandbox) │ │ (CPU)      │ │ (docker build,   │  │
│ (queue,   │  │  │ train/HPO/XAI  │ │ dataset    │ │  ONNX, TensorRT) │  │
│  pub/sub, │  │  └───────────────┘ │ profiling   │ └──────────────────┘  │
│  cache)   │  │                    └────────────┘                        │
├───────────┤  └──────────────────────────┬──────────────────────────────┘
│  MinIO/S3 │◄────────────────────────────┘ artifacts, datasets, checkpoints
│ (objects) │
└───────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│              USER MODEL SERVING PLANE (per-endpoint containers)        │
│   FastAPI inference servers built by Deploy worker · nginx routing     │
│   Prometheus scrape · prediction logs → drift jobs                     │
└────────────────────────────────────────────────────────────────────────┘
```

External dependency: **Anthropic Claude API** (called from the API and the workers — never from browsers or sandboxes).

---

## 2. Components

### 2.1 Frontend (apps/web)
Next.js App Router SPA. Responsibilities: workspace shell, panels (chat, editor, visual builder, dataset explorer, training monitor, registry, deploy console), client state, WebSocket subscription management, streaming-render of AI output.

Key decisions:
- **Server state** via TanStack Query (REST) with WebSocket-driven cache invalidation: realtime events carry `{entity, id, patch?}`; handlers patch or invalidate queries. This is what makes "everything updates everything" work without bespoke wiring per page.
- **Client state** (panel layout, selections, editor buffers) via Zustand stores.
- **Model IR** rendered with React Flow; code with Monaco; charts with a single charting layer (see tech stack).
- All AI output rendered from a streaming markdown/JSON-patch protocol (see [05-api-spec.md](05-api-spec.md) §WS).

### 2.2 Core API (apps/api)
FastAPI modular monolith. Planned internal modules (today the packages are under `apps/api/src/studio_api/`, their names differ in places, and import boundaries are not enforced):

| Module     | Owns                                                |
|------------|-----------------------------------------------------|
| `auth`     | users, sessions, OAuth, API keys, RBAC              |
| `projects` | projects, members, activity feed, comments          |
| `datasets` | upload sessions, versions, splits, analysis results |
| `models`   | model IR, code files, codegen requests, templates   |
| `runs`     | training runs, metrics ingest, logs, HPO studies    |
| `registry` | registered models, versions, stages                 |
| `deploy`   | endpoints, builds, rollouts, endpoint keys          |
| `monitor`  | endpoint metrics, drift reports, alerts             |
| `docsgen`  | generated documents, pins                           |
| `agent`    | conversations, plans, tool registry, Claude client  |
| `jobs`     | Celery task definitions + dispatch, job records     |
| `events`   | domain event bus → Redis pub/sub → realtime gateway |

Design rule: modules communicate through service interfaces and **domain events**. The code does not enforce this.

### 2.3 Realtime Gateway
Thin FastAPI WebSocket app (deployable as part of the API or separately). Authenticates the WS ticket, subscribes to Redis channels (`project:{id}`, `conv:{id}`), and fans events out to connected clients. Stateless; scale horizontally.

### 2.4 Workers
Celery workers on Redis broker, split into queues so fleets scale independently:

| Queue      | Hardware                         | Jobs                                                                                   |
|------------|----------------------------------|----------------------------------------------------------------------------------------|
| `training` | GPU nodes                        | training runs, HPO trials, XAI computations (Grad-CAM, SHAP), embedding projections    |
| `analysis` | CPU nodes                        | dataset profiling, visualization precompute, drift detection, doc generation rendering |
| `build`    | CPU (docker-in-docker or kaniko) | inference image builds, ONNX/TorchScript/TensorRT exports, sandbox test execution      |

**Training job anatomy (design; today the worker starts the trainer through `sandbox_runner` and tails `metrics.jsonl`, see [ARCHITECTURE.md](../ARCHITECTURE.md))**: worker materializes the code snapshot + config + dataset mount, launches the **sandbox container** (see §4), tails a metrics socket from the training process (a thin `studio_sdk` shim inside the sandbox emits JSON metric events), persists metrics to Postgres (batched) and publishes to Redis pub/sub for live UI. On exit: uploads checkpoints/artifacts to object storage, records final status; on failure triggers the AI Debugger pipeline (FR-9).

### 2.5 Agent Orchestrator
Lives inside the Core API (`agent` module). Runs the Claude tool-use loop, exposes typed tools that call internal service interfaces, enforces the plan/approval state machine, and streams output to the conversation channel. Full design: [06-ai-agent-spec.md](06-ai-agent-spec.md).

### 2.6 Serving Plane
Each deployed endpoint = one container built by the build worker from a generated FastAPI inference server template. A routing layer (nginx, dynamic config) maps `/{endpoint-slug}` → container. Health checks gate blue/green cutover. Prometheus scrapes each container; prediction samples are logged to object storage for drift jobs.

---

## 3. Data Flows (key sequences)

### 3.1 "Build a CNN that classifies brain MRI images"
1. User message → `POST /conversations/{id}/messages` → agent orchestrator.
2. Agent calls tools: `get_dataset_summary`, `get_hardware_profile` → drafts a **plan** (create model, generate code, configure training, run) → plan streamed to UI; state `awaiting_approval`.
3. User approves → orchestrator executes steps via tools: `create_model_from_ir`, `generate_code` (Claude codegen conditioned on dataset), `run_sandbox_tests`, `create_training_run`.
4. Each step's result is a domain event → Redis → WS → UI updates (file tree, diagram, run card) in real time.

### 3.2 Live training telemetry
Design (today: the trainer appends to `metrics.jsonl`, the worker tails it and publishes on the `project:{id}` channel). Sandboxed trainer → `studio_sdk` emits metric JSON on local socket → worker batches → (a) Postgres `run_metrics` (source of truth), (b) Redis `run:{id}` channel → gateway → browser chart. Reconnect: client fetches `GET /runs/{id}/metrics?after_step=N` then resumes WS.

### 3.3 Code ⇄ Diagram sync
Editor save → `PUT /models/{id}/code` → server parses code → IR (AST-based extractor for the supported layer set) → stores both → emits `model.updated` with IR → diagram re-renders. Diagram edit → IR mutation → codegen renders code → same event. Conflicts resolved last-write-wins with version numbers; concurrent editors warned via presence.

### 3.4 One-click deploy
Registry version → `POST /deployments` → build worker: render server template, `docker build`, smoke-test container (`/health`, sample `/predict`), push to internal registry → deploy: start new container, health-gate, switch route, keep previous for rollback → events stream status to the Deploy console.

---

## 4. Sandbox Execution (security-critical)

All user/AI-generated Python is launched through `sandbox_runner.py`. The default `subprocess` mode is **not isolated**. The list below is the design; `container` mode, and `broker` mode for an API and workers that are containers themselves (the production stack), implement the image, read-only rootfs, no network, CPU/RAM/PID caps, non-root and dropped capabilities, but no GPU, disk quota or training wall-clock limit:
- Image set by `STUDIO_SANDBOX_IMAGE` (default `studio-api:dev`, the API/worker image), read-only rootfs except `/workspace` (the job's mounted directory) and `/tmp` (tmpfs).
- **No network** by default (`--network none`); package installs happen at image-build time or via an allowlisted internal PyPI proxy in the build step, never during training.
- Resource limits: CPU shares, RAM cap, GPU assignment via device requests, disk quota, wall-clock timeout.
- Non-root UID, all capabilities dropped, seccomp default profile; gVisor (`runsc`) where available.
- Secrets are never mounted; the metrics socket is the only channel out.
Full policy: [08-security.md](08-security.md).

---

## 5. Cross-Cutting Concerns

- **Domain events**: every module emits `entity.verb` events (e.g., `run.metric_appended`, `deployment.status_changed`) onto an internal bus; subscribers include the realtime gateway, activity feed, and agent context refresher. Events are the backbone of the "one organism" UX.
- **Idempotency**: all job handlers take a `job_id` and are safe to re-run; client mutations are to accept an `Idempotency-Key` header (not implemented).
- **Migrations**: Alembic, forward-only, reviewed in PRs.
- **Configuration**: 12-factor via environment; a single `settings.py` (pydantic-settings) per service.
- **Observability**: OpenTelemetry traces propagate API → Celery → sandbox boundary (span links); Prometheus metrics from API, workers, serving plane; Grafana + Sentry.

---

## 6. Scaling Path & Later Extraction

| Pressure point  | First response                                               | Extraction path                                                |
|-----------------|--------------------------------------------------------------|----------------------------------------------------------------|
| AI traffic      | More API replicas (agent is I/O-bound)                       | Extract `agent` module into its own service                    |
| Training demand | Add GPU worker nodes (queue-based, trivial)                  | Kubernetes + Kueue/Volcano for gang scheduling; multi-node DDP |
| Realtime fanout | More gateway replicas | Dedicated WS service + Redis Streams |
| Serving plane   | More serving hosts                                           | K8s per-endpoint Deployments + KEDA autoscaling                |

Decisions deliberately deferred: multi-region, multi-node training, event sourcing, service mesh.

---

## 7. Architecture Decision Records (summary)

| ADR   | Decision                                                   | Why                                                                           |
|-------|------------------------------------------------------------|-------------------------------------------------------------------------------|
| ADR-1 | Modular monolith over microservices                        | Team size, iteration speed; boundaries enforced in-code                       |
| ADR-2 | FastAPI/Python backend                                     | Native PyTorch ecosystem, shared language with workers, first-class async     |
| ADR-3 | Celery + Redis for jobs                                    | Mature, queue-per-fleet, good Windows-dev story via WSL/containers            |
| ADR-4 | Typed model IR as canonical representation                 | Only reliable way to keep code/diagram/NL in sync (FR-5.4)                    |
| ADR-5 | Postgres for metrics time series (partitioned) over a TSDB | One fewer system; volumes at v1.0 scale fit comfortably; revisit at >10⁹ rows |
| ADR-6 | Claude API with tool-use loop, orchestrated server-side    | Model quality for planning/codegen; keys never client-side                    |
| ADR-7 | Per-endpoint containers over shared multi-model server     | Isolation, simple blue/green, per-tenant limits                               |
| ADR-8 | MinIO (S3 API) for all binary artifacts                    | Local-dev parity with cloud S3                                                |
