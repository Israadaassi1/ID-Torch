# PyTorch Studio AI — Software Requirements Specification (SRS)

| Field       | Value                                                                           |
|-------------|---------------------------------------------------------------------------------|
| Document    | SRS                                                                             |
| Version     | 1.0                                                                             |
| Date        | 2026-07-12                                                                      |
| Conventions | RFC 2119 (MUST / SHOULD / MAY). Requirement IDs are stable — never renumber, only append. |
| Related     | [00-product-vision.md](00-product-vision.md), [02-architecture.md](02-architecture.md), [04-data-model.md](04-data-model.md), [05-api-spec.md](05-api-spec.md) |

---

## 1. Introduction

### 1.1 Purpose
Defines the functional and non-functional requirements for PyTorch Studio AI v1.0. This is the contract between product vision and implementation; every roadmap task in [ROADMAP.md](ROADMAP.md) traces to requirement IDs here.

### 1.2 Scope
A web platform (SPA + API + workers) covering the complete ML lifecycle: project creation, dataset management and analysis, model authoring (code / visual / natural language), training with live monitoring, experiment tracking, debugging, hyperparameter optimization, explainability, model registry, deployment, production monitoring, documentation generation, collaboration, and learning mode — all orchestrated by an AI assistant.

### 1.3 Definitions
| Term | Meaning |
|---|---|
| Project | Top-level container: datasets, code, models, experiments, deployments, members. |
| Run / Experiment | One training execution with a config, metrics, artifacts, and logs. |
| Artifact | Any produced file: checkpoint, ONNX export, plot, report. |
| Agent | The server-side AI orchestration that plans and executes tool calls against a project. |
| Plan | An ordered list of AI-proposed steps requiring user approval before execution. |
| Sandbox | Isolated container in which user/AI-generated code executes. |
| Worker | Background process executing jobs (training, analysis, HPO, export). |

---

## 2. Functional Requirements

### FR-1 Accounts, Auth & Workspaces
- **FR-1.1** Users MUST be able to register with email+password and via OAuth (GitHub, Google).
- **FR-1.2** Auth MUST use short-lived JWT access tokens (≤15 min) + rotating refresh tokens.
- **FR-1.3** Roles per project: `owner`, `admin`, `editor`, `viewer`. Permissions MUST be enforced server-side on every endpoint.
- **FR-1.4** Users MUST be able to create/rename/archive/delete projects; deletion requires typed confirmation and soft-deletes for 30 days.
- **FR-1.5** API keys (per user, scoped per project) MUST be supported for programmatic access.

### FR-2 AI Assistant & Agent Core
- **FR-2.1** Every project MUST have a persistent AI conversation with full history.
- **FR-2.2** The assistant MUST have project context: dataset schemas/statistics, current code, model architectures, experiment history, deployment state.
- **FR-2.3** For any mutating request ("build a CNN…", "deploy this model"), the agent MUST produce a **plan** (ordered steps) that the user can approve all, approve per-step, edit, or reject. No project mutation without an approved plan, except in user-enabled "auto-approve" mode (per project, off by default).
- **FR-2.4** Agent responses MUST stream token-by-token to the UI.
- **FR-2.5** The agent MUST operate through typed tools (see [06-ai-agent-spec.md](06-ai-agent-spec.md)); free-form shell access is prohibited outside the sandbox tool.
- **FR-2.6** The agent MUST cite what it changed (files, configs, records) after executing a plan step.
- **FR-2.7** The agent MUST answer analytical questions (e.g., "why is validation accuracy decreasing?") using real project data fetched via tools, not fabrication; when data is unavailable it MUST say so.
- **FR-2.8** Conversation history MUST survive context-window limits via server-side compaction/summarization.

### FR-3 Dataset Studio
- **FR-3.1** Upload: images (folder/zip), CSV, JSON/JSONL, audio (wav/mp3/flac), video (mp4), text (txt/md). Max 10 GB per dataset in v1.0; resumable chunked uploads REQUIRED over 100 MB.
- **FR-3.2** Registered dataset sources: local upload, public URL, Hugging Face datasets id, torchvision built-ins.
- **FR-3.3** On ingest, an automatic analysis job MUST compute (as applicable to modality): row/sample counts, schema and dtype inference, missing values, class balance, duplicate detection, corrupted-file detection, basic statistics (mean/std/min/max/cardinality), image size/channel distributions, text length/token statistics, audio duration/sample-rate stats.
- **FR-3.4** The analyzer SHOULD flag potential data leakage (e.g., duplicate rows across train/val splits, target leakage via near-perfect single-feature correlation).
- **FR-3.5** The AI MUST produce a human-readable dataset report with recommended preprocessing (normalization, augmentation, resampling, split strategy).
- **FR-3.6** Users MUST be able to define named versioned splits (train/val/test) with deterministic seeds.
- **FR-3.7** Dataset versions are immutable; edits create a new version.

### FR-4 Visual Data Understanding
- **FR-4.1** Auto-generated visualizations per modality: class distribution bars, correlation matrix, feature distributions/histograms, image gallery with label filtering, embedding projection (UMAP/t-SNE via a job), text stats, audio waveforms, time-series trends.
- **FR-4.2** Visualizations MUST render from precomputed summaries (never ship raw datasets to the browser); interactive drill-down MAY fetch samples on demand.
- **FR-4.3** All charts MUST be exportable as PNG and embeddable in generated reports.

### FR-5 Model Builder (Tri-Modal)
- **FR-5.1** Code editor: Monaco-based, Python/PyTorch syntax, diagnostics, AI inline actions (explain, refactor, fix).
- **FR-5.2** Visual builder: drag-and-drop graph of layers/blocks with typed ports; invalid connections (shape/dtype mismatch) MUST be rejected with an explanation.
- **FR-5.3** Natural language: "convert this CNN to a Vision Transformer" MUST produce a plan + diff preview.
- **FR-5.4** **Synchronization**: the canonical representation is a typed model graph (IR). Code ⇄ IR ⇄ diagram conversions MUST round-trip for the supported layer set (see Appendix A). Code that falls outside the IR (custom modules) MUST still run; the diagram then shows an opaque "custom module" node rather than failing.
- **FR-5.5** Shape inference MUST propagate through the graph and display per-layer output shapes and parameter/FLOP counts.
- **FR-5.6** Template gallery: image classification, object detection (fine-tune), segmentation, text classification, seq2seq/fine-tune, tabular regression/classification, audio classification.

### FR-6 Code Generation
- **FR-6.1** Generated projects MUST include: `model.py`, `dataset.py`, `train.py`, `evaluate.py`, `config.yaml`, `README.md`, unit tests, and a deployment template.
- **FR-6.2** Generation MUST be conditioned on the actual dataset (shapes, classes, size), selected hardware (CPU/GPU, VRAM), and task.
- **FR-6.3** Generated training code MUST include validation loop, metric computation, structured logging, checkpointing (best + last), early stopping, seed control, and AMP (mixed precision) where GPU is available.
- **FR-6.4** All generated code MUST pass lint (ruff) and its own generated unit tests in the sandbox before being presented as "ready".

### FR-7 Training Center
- **FR-7.1** Training runs execute as sandboxed jobs on worker nodes; the UI MUST never block on training.
- **FR-7.2** Live telemetry streamed at ≥1 Hz: loss/metric curves (train+val), GPU utilization, GPU/CPU memory, learning rate, gradient norm, throughput (samples/s), epoch/step progress, ETA, best checkpoint so far, early-stopping counter.
- **FR-7.3** Users MUST be able to pause (checkpoint+suspend), resume, and stop runs.
- **FR-7.4** Divergence detection: NaN/Inf loss, loss explosion (>10× rolling median), dead gradients. On detection the AI MUST post a diagnosis and suggested fixes into the run page and conversation.
- **FR-7.5** Logs (stdout/stderr) MUST be captured, streamed live, and retained per run.
- **FR-7.6** Multi-GPU (single-node DDP) SHOULD be supported in v1.0; multi-node is out of scope.

### FR-8 Experiment Intelligence
- **FR-8.1** Every run stores: full config, code snapshot (git-style content hash), dataset version, environment (package versions, CUDA), metrics time series, artifacts.
- **FR-8.2** Run comparison view: overlaid curves, config diff, metric deltas.
- **FR-8.3** The AI MUST generate a comparison narrative: which hyperparameters changed, likely cause of performance difference, overfitting detection (train/val gap analysis), statistical significance when ≥3 seeds exist.
- **FR-8.4** Natural-language experiment search ("runs where lr < 1e-3 and val_acc > 0.9") MUST be supported via the agent translating to structured queries.
- **FR-8.5** Any run MUST be reproducible: one click re-launches with identical config, code snapshot, dataset version, and seed.

### FR-9 AI Debugger
- **FR-9.1** On job failure, the system MUST capture the stack trace, last N log lines, config, and environment, and automatically produce an AI diagnosis: root cause, explanation in plain language, and one or more concrete fixes (as an applyable plan).
- **FR-9.2** Recognized error classes with specialized handling: shape/dimension mismatch, device mismatch (CPU/CUDA), CUDA OOM, dtype errors, dataloader worker crashes, dependency conflicts, exploding/vanishing gradients, corrupt-sample failures.
- **FR-9.3** The debugger MUST link the diagnosis to the offending code lines when identifiable.

### FR-10 Hyperparameter Optimization
- **FR-10.1** HPO studies over any run config using Optuna: search space definable by the user or proposed by the AI from the objective ("maximize val accuracy under 2 GB VRAM and 30 min budget").
- **FR-10.2** Supported algorithms: TPE (default), random, grid; ASHA/median pruning for early stopping of trials.
- **FR-10.3** Live study dashboard: parallel-coordinates plot, param importance, best-trial tracking.
- **FR-10.4** On completion the AI MUST summarize and recommend a configuration, and offer to promote it to a full training run.

### FR-11 Explainable AI
- **FR-11.1** For vision models: Grad-CAM/Grad-CAM++ overlays, activation maps per layer, saliency maps.
- **FR-11.2** For tabular models: SHAP values (global + per-prediction), permutation feature importance.
- **FR-11.3** For text models (transformers): attention visualization per head/layer.
- **FR-11.4** Embedding-space explorer: 2-D projection of penultimate-layer embeddings with label coloring.
- **FR-11.5** Prediction inspector: run any registered model on a sample and show confidence distribution + applicable explanations.

### FR-12 Model Registry
- **FR-12.1** Registering a model captures: checkpoint(s), source run, metrics, dataset version, architecture summary, size, input/output signature.
- **FR-12.2** Semantic versioning per registered model name (`v1`, `v2`, …) with stage labels: `none`, `staging`, `production`, `archived`.
- **FR-12.3** Checkpoint download, internal sharing (project members), version comparison, and one-click rollback of the `production` label MUST be supported.
- **FR-12.4** Registry entries are immutable once created.

### FR-13 Deployment Center
- **FR-13.1** One-click deployment of any registry version to a managed endpoint: the platform generates a FastAPI inference server + Dockerfile, builds the image, and runs it with health checks.
- **FR-13.2** Export targets: TorchScript, ONNX (with parity validation against a sample batch), optional TensorRT optimization when GPU deploy target is selected, TorchServe config bundle.
- **FR-13.3** Every endpoint MUST expose: `POST /predict`, `GET /health`, `GET /metadata`, and auto-generated OpenAPI docs.
- **FR-13.4** Endpoint auth via per-endpoint API keys; rate limiting configurable.
- **FR-13.5** Blue/green update: deploying a new version keeps the old one until the new one is healthy; instant rollback REQUIRED.
- **FR-13.6** Downloadable "self-host bundle" (Dockerfile + server + weights + README) for users deploying elsewhere.

### FR-14 Production Monitoring
- **FR-14.1** Per-endpoint metrics: request rate, latency (p50/p95/p99), error rate, CPU/GPU/memory of the serving container.
- **FR-14.2** Prediction logging (configurable sampling) with input-feature statistics.
- **FR-14.3** Drift detection jobs (scheduled): input drift (PSI/KS tests vs. training distribution), prediction drift, data-quality checks (nulls, out-of-range).
- **FR-14.4** Alert rules (threshold + anomaly) delivering to in-app inbox and email; each alert MUST include an AI-generated explanation and recommended action.

### FR-15 Documentation Generator
- **FR-15.1** On demand (and after major events), generate: project README, model cards, experiment reports, deployment guide, API reference, architecture diagram (from the model IR).
- **FR-15.2** Output formats: rendered in-app + Markdown export + PDF export.
- **FR-15.3** Docs MUST be regenerable and diffable; the user can pin sections against regeneration.

### FR-16 Collaboration
- **FR-16.1** Project invitations by email with role assignment.
- **FR-16.2** Comment threads on: runs, models, datasets, and code files (line-anchored).
- **FR-16.3** Activity feed per project; version history of code and configs.
- **FR-16.4** Approval workflow: promoting a model to `production` MAY require approval from an `admin`+ (per-project setting).
- **FR-16.5** The AI MUST be able to summarize a comment thread or the recent activity feed and generate action items.
- **FR-16.6** Real-time presence (who is viewing what) SHOULD be shown in the workspace.

### FR-17 Learning Mode
- **FR-17.1** Toggleable per user. When on, every layer node/diagram element is clickable and opens an explainer: purpose, mathematical operation (LaTeX rendered), computational cost, common alternatives, best practices, link to official PyTorch docs.
- **FR-17.2** Explainers for the supported layer set (Appendix A) are curated + cached; unknown layers fall back to AI-generated explainers, clearly labeled.
- **FR-17.3** The AI assistant in learning mode MUST bias toward explanations, analogies, and "what to try next" pedagogy.

---

## 3. Non-Functional Requirements

### NFR-1 Performance
- API p95 latency < 300 ms for CRUD endpoints; < 1 s for aggregate/analytics endpoints.
- First token of AI streaming responses < 2.5 s p95.
- Training telemetry end-to-end (worker → browser) latency < 2 s.
- Dataset auto-analysis for a 1 GB tabular/image dataset completes < 60 s.
- Frontend: LCP < 2.5 s, interaction latency < 100 ms, 60 fps animations on mid-range hardware.

### NFR-2 Scalability
- v1.0 target: 1,000 concurrent users, 100 concurrent training jobs, 200 live WebSocket telemetry streams per API node (horizontally scalable via Redis pub/sub).
- All services stateless except DB/Redis/object storage; horizontal scaling by replication.

### NFR-3 Reliability
- 99.5% monthly availability target for the control plane.
- Training jobs MUST survive API restarts (jobs owned by workers; state in DB).
- At-least-once job execution with idempotent job handlers; checkpoint-based resume for interrupted training.
- Daily automated DB backups, 30-day retention; object storage versioning enabled.

### NFR-4 Security
See [08-security.md](08-security.md). Headlines: all user/AI code executes in network-isolated sandboxes with CPU/RAM/disk/time limits; secrets never enter sandboxes; TLS everywhere; OWASP ASVS L2 alignment; audit log for privileged actions.

### NFR-5 Usability & Accessibility
- WCAG 2.1 AA for core flows; full keyboard navigation of the workspace; `prefers-reduced-motion` respected.
- Empty states always offer an AI-suggested next action.

### NFR-6 Observability
- Structured JSON logs with request IDs across services; OpenTelemetry traces; Prometheus metrics; Grafana dashboards; Sentry error tracking (frontend + backend).

### NFR-7 Cost Controls
- Per-user and per-project quotas: storage, GPU-hours, AI tokens/day. Enforced server-side with clear UI feedback.
- AI layer MUST use prompt caching and model-tier routing to control token spend (see [06-ai-agent-spec.md](06-ai-agent-spec.md)).

### NFR-8 Maintainability
- Monorepo, typed end-to-end (TypeScript strict, Python typed + mypy), CI gates: lint, typecheck, tests, build.
- API versioned under `/api/v1`; breaking changes require a new version.

---

## 4. Constraints & Assumptions
- PyTorch ≥ 2.4 is the only supported training framework in v1.0.
- GPU workers use NVIDIA CUDA; AMD/Apple silicon not supported server-side in v1.0.
- The AI layer uses the Anthropic Claude API (see tech stack); an abstraction seam MUST allow provider substitution.
- Browser support: last 2 versions of Chrome, Edge, Firefox, Safari.

---

## Appendix A — Supported IR Layer Set (v1.0)

`Linear, Conv1d/2d, ConvTranspose2d, BatchNorm1d/2d, LayerNorm, GroupNorm, Dropout, ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh, Softmax, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, Flatten, Embedding, LSTM, GRU, MultiheadAttention, TransformerEncoderLayer, TransformerDecoderLayer, Upsample, Identity, Sequential/Residual/Concat composite blocks` — plus torchvision/timm/transformers backbone nodes (treated as pretrained composite blocks with freeze/unfreeze controls).

## Appendix B — Traceability
Each roadmap phase in [ROADMAP.md](ROADMAP.md) lists the FR/NFR IDs it delivers. PRs SHOULD reference requirement IDs in their descriptions.
