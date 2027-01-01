# Architecture

How the code is built today. The original design is [docs/02-architecture.md](docs/02-architecture.md); its modular-monolith shape still holds, but its serving plane, GPU fleets and `studio_sdk` socket were not built. Known gaps are in [docs/STATUS.md](docs/STATUS.md).

Paths below are relative to `apps/api/src/studio_api/` unless they start with `apps/`, `packages/` or `infra/`.

## Components

| Component | What it is |
|---|---|
| Web | Next.js app (`apps/web`). Calls the REST API with a generated client and holds one WebSocket. Only a 401 from refresh signs the user out; otherwise it keeps the session, shows a banner and retries (`apps/web/src/lib/auth-store.ts`). |
| API | One FastAPI app (`main.py`). It serves REST, the WebSocket gateway, the AI agent loop and deployed-model predictions. |
| Worker | Celery (`jobs/celery_app.py`), same code and image as the API. |
| Beat | Celery beat. Without it no scheduled task runs. |
| Sandbox broker | Production only. Starts the containers that run user code (see [Sandbox](#sandbox)). |
| Model IR | `packages/ir`: a typed layer graph, shape inference, costs, and code to IR and back. |
| PostgreSQL | All state, including jobs, metrics, logs and the prediction log. |
| Redis | Celery broker, WebSocket pub/sub, presence, WebSocket tickets, rate limits. |
| MinIO (S3) | Datasets, code snapshots, checkpoints, charts, exports, bundles, backups. |
| Sandbox | The process or container that runs user and generated code (`sandbox_runner.py`). |
| Anthropic API | Used by the API and the workers when `STUDIO_ANTHROPIC_API_KEY` is set (`agent/llm_client.py`). |

```mermaid
flowchart LR
  B[Browser] -- REST, WebSocket --> API[FastAPI app]
  B -- presigned upload and download --> S3[(MinIO)]
  C[Endpoint client] -- predict, X-Endpoint-Key --> API
  API --> PG[(PostgreSQL)]
  API --> R[(Redis)]
  API --> S3
  API -- enqueue --> R
  R -- tasks --> W[Celery worker]
  BT[Celery beat] -- schedules --> R
  W --> PG
  W --> S3
  W -- events --> R
  R -- pub/sub --> API
  API -- predict sample, codegen gate, agent snippet --> SB[Sandbox]
  W -- train, tune, explain, export --> SB
  API -.-> LLM[Anthropic API]
  W -.-> LLM
```

## The main loop

1. **Upload.** The API opens a multipart upload and returns presigned URLs. The browser sends the parts to MinIO. Each upload gets its own directory in the bucket. On completion the API checks the storage quota, creates a dataset version (numbered under a row lock) and enqueues `analysis.dataset_ingest` (`datasets/service.py`). URL, Hugging Face and torchvision sources are fetched by a worker and then take the same path (`datasets/fetch.py`). Hugging Face datasets are first converted from Parquet (`datasets/huggingface.py`). URL and Hugging Face downloads only connect to public addresses, checked on every redirect (`safe_http.py`).
2. **Profile and split.** Ingest detects the modality, computes statistics and writes chart data (`datasets/ingest.py`, `datasets/profilers.py`). A leakage check and, with an AI key, a written report are separate jobs. Splits create a new dataset version (`datasets/splits.py`).
3. **Build a model.** A model version holds an IR (when the code can be parsed) and a code snapshot in MinIO. It comes from a template, the builder (a list or a canvas), the code editor or AI generation (`mlmodels/`). Layers the parser does not know become `Custom` nodes.
4. **Train.** `POST /projects/{id}/runs` enqueues `training.run`. The worker writes code, trainer, config and data into a temporary workspace and starts the trainer in the sandbox (`training/executor.py`). The data's modality picks the trainer; segmentation and detection datasets have their own, a seq2seq model trains on an ordinary table with a source and a target text column, and a model and dataset that do not fit are refused before a run is created (`training/trainers.py`). For a model with a `PretrainedBackbone` layer the worker also puts the ImageNet weights in the workspace: from object storage, or from PyTorch's server the first time, checked against a fixed checksum (`training/pretrained.py`). The sandbox has no network, and everything after training loads a checkpoint. It tails `metrics.jsonl` and the output into Postgres and publishes them. Progress within an epoch is published about once a second as `run.progress` and never stored. Output lines are cut at 4000 bytes, and metric points are upserted. A non-finite loss ends the run as diverged. Checkpoints go to MinIO, resume state before `last.pt`.
5. **Tune.** `training.hpo_study` runs Optuna (`hpo/runner.py`). A study with a model version trains that model with the real trainer (`hpo/model_trial.py`). Without one it trains a built-in network in the worker. A trial over its time or memory limit is pruned (`hpo/budget.py`). Maximize optimizes `val_accuracy` (`val_miou` for segmentation, `val_map50` for detection, `val_token_accuracy` for seq2seq); minimize optimizes `val_loss`. Trials run one at a time. The Tune page shows them as they finish, cancels through the job, and promotes the best settings to a run.
6. **Explain.** `analysis.explain` runs the explanation script in the sandbox (`explain/`). The prediction inspector runs synchronously from the API.
7. **Register.** A successful run becomes an immutable registry version. Stages can require approval (`registry/`).
8. **Deploy.** `build.deployment` exports TorchScript and ONNX in the sandbox, checks parity, and writes a self-host zip and a TorchServe archive (`deploy/build.py`, `deploy/bundle.py`). During a redeploy the status is `deploying` and the old build keeps serving until the new one is activated. A failed build leaves the old one serving. If a newer build was already activated, the older one is discarded. A stopped endpoint stays off while it rebuilds. Rollback supersedes a build in flight, and a superseded or reaped build cannot activate.
9. **Predict.** `POST /api/v1/endpoints/{slug}/predict` with `X-Endpoint-Key`. The model runs in a sandbox process of its own, never in the API. The API starts one per build at the first request, talks to it in JSON lines over stdin and stdout, and checks every reply (`deploy/inference.py`, `deploy/serve_script.py`). Each API process keeps at most 4, and stops one after 10 idle minutes. A model that crashes, hangs or answers wrongly loses its process; the next request starts a new one.
10. **Monitor.** Predictions are logged to Postgres, sampled per deployment. Beat enqueues drift (PSI, Kolmogorov-Smirnov) and serving-alert checks every hour (`monitor/`), during a redeploy too. An alert is stored and sent first; its AI explanation is added afterwards.

## Jobs and queues

The `jobs` table is the record of truth; Celery only delivers the job id (`jobs/service.py`, `jobs/tasks.py`).

| Queue | Job kinds |
|---|---|
| `training` | `training.run`, `training.hpo_study` |
| `analysis` | dataset ingest, fetch, report, leakage; explain; drift and alert checks; run diagnosis |
| `build` | `build.deployment` |

The compose stack runs one worker on all three queues. The queue's GPU label in the code comments is not acted on.

- A handler is claimed with a conditional update, so a cancel or a duplicate delivery cannot be overwritten (`jobs/runtime.py`).
- When a job fails or is cancelled, its outcome and the row it drives are saved in one transaction.
- Run status changes are conditional updates, so pause, stop, resume and the executor cannot overwrite each other. An advisory lock in Postgres lets one handler train a run at a time (`training/executor.py`).
- While it runs, a thread updates the job every 60 s. A `running` job quiet for 30 minutes is marked failed by the reaper every 10 minutes (`jobs/service.py`, `reap_stale_jobs`).
- A queued job that no worker picks up is sent again. A redelivery right after a worker crash is dropped while the heartbeat looks fresh; the reaper fails that job. A job is given up after 24 hours only if its queue shows no activity.
- When a job dies or is cancelled, the run, study, build, explanation or dataset version it drove is closed out (`jobs/abandoned.py`).

Scheduled tasks (`beat_schedule`): interrupted assistant plans every minute, drift checks hourly, project purge 03:00, database backup 03:30, reaper every 10 minutes.

## AI assistant

The loop runs inside the HTTP request (`agent/orchestrator.py`). Changing tool calls become a plan to approve. Each tool call gets its own database session. A running plan updates `plans.updated_at` every 15 s; Beat, or opening the conversation, closes a plan that has been silent for 5 minutes. The stop, pause and resume tools call the run routes (`agent/tools.py`).

## Realtime

The client gets a one-time ticket (60 s) from `GET /api/v1/ws/ticket`, opens `/api/v1/ws`, and subscribes to `project:{id}` or `conv:{id}`. Membership and the API key are checked at subscribe time and again every 20 s or less (`realtime/router.py`). API and workers publish to Redis (`events/service.py`). Events are best-effort: the client refetches over REST. The overview, Runs, Tune and Deploy pages refetch when events arrive.

## Sandbox

Every run of user or generated code goes through `resolve_launch`. It has three modes, set by `STUDIO_SANDBOX_MODE`:

- `subprocess` (default): a child process with credential-looking environment variables removed (`sandbox_env.py`). No isolation.
- `container`: `docker run` with no network, non-root, no capabilities, read-only root, CPU, memory and PID caps. It needs the API and workers directly on the Docker host, and passes no GPU.
- `broker`: the same `docker run`, for an API and workers that are containers themselves (`compose.prod.yaml`). `sandbox_broker.py` runs as its own service, the only one with the Docker socket. `sandbox_client.py` sends it a workspace name, a Python command and the output pipes over a unix socket; the broker chooses every Docker option. Workspaces live on a volume shared by the API and the worker, and each sandbox sees only its own directory.

In all modes, files that come back are opened without following links and are size-capped (`read_output`, `copy_output`). An oversized or unsafe file fails the job.

## Access control

- Users sign in with a short-lived JWT and a rotating refresh token. A token rotated at most 10 s ago is accepted again; logout ends the whole token family (`auth/service.py`). GitHub and Google sign-in are optional (`auth/oauth.py`); each linked account is a row in `oauth_identities`, and a first sign-in links to an existing account with the same verified email. That first link removes the account's unverified password, sessions and API keys (`drop_unverified_access`). Raising `users.session_epoch` ends every access token and WebSocket of a user.
- Refresh and logout are rate-limited per token and per IP; other `/auth` routes per IP (`ratelimit/middleware.py`). 429 and 500 answers carry CORS headers (`main.py`). Outside `STUDIO_ENV=dev` the app refuses to start with the public development JWT secret (`settings.py`).
- Project roles are viewer, editor, admin and owner. `require_project_role` returns 404 to non-members and 403 to a role that is too low (`projects/deps.py`).
- A project API key (`psa_` prefix, sent as `Authorization: Bearer`) acts as its owner, limited to one project. A query hook hides every other membership row from that request (`projects/scope.py`). Account and credential actions, and approving an assistant plan, refuse keys (`auth/deps.py`), and a key cannot turn on `auto_approve_agent` or turn off `require_prod_approval` (`projects/router.py`), or move a model to production while that is on (`registry/router.py`, `agent/tools.py`).
- Deployment endpoint keys are separate. They are sent as `X-Endpoint-Key` and only call `predict`.

## Decisions and trade-offs

| Decision | Gain | Cost |
|---|---|---|
| One API app and one worker image | One codebase, one dependency set | The worker image carries the web server's dependencies and the reverse |
| `jobs` table as truth, no Celery result backend | Recovery and cancellation do not depend on the broker | More state handling in `jobs/` |
| Sandbox as a function that rewrites the command | Callers keep their own streaming and cancellation | Each new caller must remember to use it |
| `subprocess` sandbox by default | Works without Docker access, including in compose | No isolation until an operator changes it |
| Models served from sandboxes that the API starts | A hostile model cannot reach the API; no per-endpoint infrastructure | The first prediction waits for a start; one request at a time per model and API process |
| API-key limit applied to the session, not to each route | New routes are covered without extra code | Only ORM selects are filtered; hand-opened sessions need `limit_to_project` |
| IR with opaque `Custom` nodes | Unknown layers no longer make a file unparseable | Shapes and costs after them are unknown, and code generation refuses them |
| Metrics in plain Postgres tables | One store | No downsampling or partitioning |
| CPU-only PyTorch wheel | Much smaller image | No GPU training in the shipped image |
