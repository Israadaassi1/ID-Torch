<p align="center">
  <img src="docs/assets/hero.svg" alt="ID-Torch: the PyTorch model lifecycle, in one workspace" width="100%">
</p>

<p align="center">
  <a href="#status"><img alt="Status: in development" src="https://img.shields.io/badge/status-in%20development-f59e0b?style=flat-square&labelColor=11141b"></a>
  <img alt="PyTorch 2.13" src="https://img.shields.io/badge/PyTorch-2.13-7c5cff?style=flat-square&logo=pytorch&logoColor=white&labelColor=11141b">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12+-7c5cff?style=flat-square&logo=python&logoColor=white&labelColor=11141b">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-async-22d3ee?style=flat-square&logo=fastapi&logoColor=white&labelColor=11141b">
  <img alt="Next.js 16" src="https://img.shields.io/badge/Next.js-16-22d3ee?style=flat-square&logo=nextdotjs&logoColor=white&labelColor=11141b">
  <img alt="PostgreSQL 16" src="https://img.shields.io/badge/PostgreSQL-16-34d399?style=flat-square&logo=postgresql&logoColor=white&labelColor=11141b">
  <img alt="mypy strict" src="https://img.shields.io/badge/mypy-strict-34d399?style=flat-square&labelColor=11141b">
</p>

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#see-it-work">Demo</a> ·
  <a href="#how-it-is-built">Architecture</a> ·
  <a href="#engineering-highlights">Engineering</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#skills-developed">Skills</a> ·
  <a href="#status">Status</a>
</p>

> [!NOTE]
> **ID-Torch is in active development.** The main workflow runs today in the development stack, but it is not ready for production. See [Status](#status) for what is done and what is not.

**ID-Torch is a web platform that takes a PyTorch model from raw data to a monitored endpoint.** You upload a dataset, build a network, train it and watch the curves live, compare and tune runs, explain predictions, then deploy the model and get told when its input data drifts. An optional AI engineer can do the same work, and proposes its changes as a plan you approve.

<p align="center">
  <img src="docs/assets/live-training.gif" alt="A training run in ID-Torch: the epoch counter, loss curve, validation accuracy and logs update live until the run succeeds" width="100%">
</p>
<p align="center"><em>A real recording, sped up: a CNN learning handwritten digits on a CPU. Metrics arrive over a WebSocket.</em></p>

## Why it exists

A model usually crosses five or six disconnected tools on its way to production: a notebook, a training script, a tracking dashboard, a tuning library, an export script, a server. Each hand-off loses context. Weeks later it is hard to say which data and which code produced the model that is live.

| Common problem | What ID-Torch does about it |
|---|---|
| "Which data trained this model?" | Every run records its dataset version, code hash, seed, configuration and environment, and can be reproduced in one click. |
| Shape errors appear minutes into training | Layer shapes are checked on the model graph, before anything runs. |
| "Is it better, or was it lucky?" | Runs repeated with several seeds are compared with Welch's t-test. |
| The exported model answers differently | TorchScript and ONNX outputs are compared with the original before an export is accepted. |
| Shipping a new version breaks the endpoint | The old build keeps serving until the new one is ready. Rollback is one action. |
| A live model quietly gets worse | Hourly checks compare live inputs with the training data and raise an alert. |
| AI assistants change things on their own | The assistant's changes wait for approval. In the production stack, its code runs in an isolated container. |

<p align="center">
  <img src="docs/assets/stats.svg" alt="130 API operations, more than 1,750 automated tests, 40 database tables, 36 agent tools, 3 sandbox modes" width="100%">
</p>

## What it does

<p align="center">
  <img src="docs/assets/lifecycle.svg" alt="The nine stages of ID-Torch: data, model, train, compare, tune, explain, register, deploy, monitor, and back to data when drift is found" width="100%">
</p>

<details>
<summary><b>Every feature, by stage</b></summary>

| Stage | Features |
|---|---|
| **Data** | Upload, URL, Hugging Face and torchvision sources. CSV, JSONL, zip, image, audio and video ingest. Image masks and COCO boxes. Profiling, stratified splits, leakage check, AI-written report. |
| **Model** | Templates for tabular, image, text, audio, segmentation, detection and text-to-text tasks. Code editor, drag-and-drop canvas or layer list, AI code edits and project generation. |
| **Train** | Live metrics and logs. Pause, resume and stop. Early stopping, divergence detection, and a diagnosis with suggested fixes when a run fails. |
| **Compare** | Overlaid learning curves, significance tests, search in plain English, one-click reproduce. |
| **Tune** | Optuna sweeps that train your own model with the real trainer. Time and memory limits per trial, live trials, cancel, retry, and promotion of the best settings to a run. |
| **Explain** | SHAP, permutation importance, Grad-CAM, Grad-CAM++, saliency, activation maps, attention, embedding maps, and a prediction inspector. |
| **Register** | Immutable versions, stages, promotion requests, and optional admin approval for production. |
| **Deploy** | TorchScript and ONNX export, hosted endpoint with keys and rate limits, self-host zip, TorchServe archive, rollback. |
| **Monitor** | Prediction log, input drift (PSI and Kolmogorov-Smirnov), missing and out-of-range values, latency and error alerts. |
| **Around it** | Roles and invitations, API keys, quotas, audit log, comments, presence, generated documents, and a learning mode that explains each layer. |

</details>

## See it work

Everything below is the running application, not a mock-up. The two demo projects use scikit-learn's wine and digits datasets.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/ui-data.png" alt="Dataset page: a stratified 70/15/15 split, class distribution and feature histograms">
      <br><b>Know the data first.</b> Each upload is profiled. Splits are seeded and stratified, so a rare class still reaches training.
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/ui-builder.png" alt="Layer builder: a CNN as a list of layers with output shapes, parameter counts, and estimates of FLOPs and memory">
      <br><b>See the cost before you train.</b> Shapes, parameters, FLOPs and memory update as you edit layers. The code stays in sync.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/assets/ui-tune.png" alt="Sweep results: parallel coordinates of 14 trials over learning rate, epochs and batch size, with the best trial in gold">
      <br><b>Tune the real model.</b> Fourteen Optuna trials, one line each. Gold is the best, ready to promote to a full run.
    </td>
    <td valign="top">
      <img src="docs/assets/ui-compare.png" alt="Comparison of six runs with significance tests and learning curves">
      <br><b>Test it, don't eyeball it.</b> Two learning rates, three seeds each. Accuracy ties, but validation loss differs significantly (p = 0.039).
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/assets/ui-gradcam.png" alt="Grad-CAM heatmaps over handwritten digits, with the true and predicted classes">
      <br><b>Look where the model looks.</b> Grad-CAM on the digits CNN: red marks the pixels that drove each prediction.
    </td>
    <td valign="top">
      <img src="docs/assets/ui-drift.png" alt="Drift report: two of thirteen features are critical, the others are stable">
      <br><b>Catch drift by name.</b> Simulated traffic with two features shifted. Exactly those two are flagged, by PSI and by KS.
    </td>
  </tr>
</table>

## How it is built

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: web app and endpoint clients call a FastAPI application; state lives in PostgreSQL, Redis and MinIO; a Celery worker takes jobs from Redis; user and AI-generated code runs in a sandbox" width="100%">
</p>

It is a modular monolith: one API app and one worker, built from the same image. The API accepts work and returns quickly, workers do the slow part, and Redis carries progress back to the browser. The worker also uses MinIO and, for AI jobs, the Claude API. Design decisions and their costs are in [ARCHITECTURE.md](ARCHITECTURE.md#decisions-and-trade-offs).

### What happens when you press Train

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as API
    participant P as PostgreSQL
    participant R as Redis
    participant W as Worker
    participant S as Sandbox

    B->>A: POST /projects/{id}/runs
    A->>P: save run and job
    A->>R: queue the job id
    A-->>B: 201, run queued
    R->>W: deliver the job id
    W->>P: claim the job (only one worker can)
    W->>S: start the trainer in its own workspace
    loop every epoch
        S-->>W: metrics and log lines
        W->>P: store them
        W->>R: publish an event
        R-->>A: pub/sub
        A-->>B: WebSocket, the chart moves
    end
    W->>S: collect checkpoints, with safety checks
    W->>P: run succeeded, best metric
```

### One model, several ways to edit it

<p align="center">
  <img src="docs/assets/model-ir.svg" alt="The layer builder, code editor, templates and AI edits write to one model graph; shape checks, cost estimates and PyTorch source are derived from it" width="100%">
</p>

[`packages/ir`](packages/ir/) turns PyTorch source into a typed graph and back. The builder, the editor and the AI all work on that one graph, so they stay in sync. A layer the parser does not know becomes a `Custom` node: the file still loads, but code cannot be regenerated from its graph.

### The AI engineer asks first

The assistant has 36 typed tools. Reading tools run at once. The 17 tools that change something become a plan.

```mermaid
flowchart LR
    U([You: train a small CNN<br/>on my images]) --> L[Claude picks tools]
    L -->|reads| Q[Run now:<br/>datasets, metrics, code]
    Q --> L
    L -->|changes| PL[/Plan with<br/>every step listed/]
    PL -->|approve| X[Run the steps in order]
    PL -->|reject| L
    X --> L
    L --> D([Answer, with results])

    classDef user fill:#7c5cff,stroke:#7c5cff,color:#fff
    classDef safe fill:#0e2a30,stroke:#22d3ee,color:#f2f4f8
    classDef gate fill:#3a2f0c,stroke:#fbbf24,color:#fff
    classDef run fill:#0f2e24,stroke:#34d399,color:#f2f4f8
    class U,D user
    class L,Q safe
    class PL gate
    class X run
```

A project admin can turn on auto-approve. So far the assistant has been tested with stand-in responses, not against the live Claude API. The rest of the platform works without an AI key.

### Running code nobody has reviewed

<p align="center">
  <img src="docs/assets/sandbox.svg" alt="Trust boundary: the API and worker pass a workspace to a broker, the only holder of the Docker socket, which starts a container with no network, no root and resource limits" width="100%">
</p>

Training a user's model means running a stranger's Python. In the production stack, every such process runs in its own container. The API never touches Docker itself. **The development stack does not isolate code**, so keep it to people you trust.

## Engineering highlights

The hard part of this project is what happens when something fails halfway.

| Problem | Solution | Code |
|---|---|---|
| Pause, stop and the trainer can all change a run at the same moment | Status changes are conditional updates on the current status, so a late writer loses instead of overwriting | [`training/executor.py`](apps/api/src/studio_api/training/executor.py) |
| A worker dies in the middle of a job | Running jobs send a heartbeat. A reaper fails silent jobs and closes the run, build or sweep they were driving | [`jobs/runtime.py`](apps/api/src/studio_api/jobs/runtime.py), [`jobs/abandoned.py`](apps/api/src/studio_api/jobs/abandoned.py) |
| A resumed run must continue, not restart | Optimizer, scaler and best-score state are saved with the weights, in an order that survives a crash between two uploads | [`training/train_script.py`](apps/api/src/studio_api/training/train_script.py) |
| Two redeploys overlap, or a build fails | The newer build wins, and a failed one never goes live. The active version changes only at the end | [`deploy/build.py`](apps/api/src/studio_api/deploy/build.py) |
| User code could plant a link that points at a secret file | Files from a workspace are opened without following links, and their size is capped | [`sandbox_runner.py`](apps/api/src/studio_api/sandbox_runner.py) |
| Starting containers needs root-like power | A small broker holds the Docker socket. It uses only the standard library, has no network, and chooses every option itself | [`sandbox_broker.py`](apps/api/src/studio_api/sandbox_broker.py) |
| A refresh token is stolen | Tokens rotate on use. Reusing an old one after a 10-second grace period ends the whole session | [`auth/service.py`](apps/api/src/studio_api/auth/service.py) |
| A dataset URL points into the private network | Only public addresses are allowed, checked again on every redirect | [`safe_http.py`](apps/api/src/studio_api/safe_http.py) |
| An API key must stay in its project | One database query hook hides every other project, so new routes are covered too | [`projects/scope.py`](apps/api/src/studio_api/projects/scope.py) |
| The API and web client drift apart | The TypeScript client is generated from OpenAPI, and CI checks the contract for breaking changes | [`check_openapi_contract.py`](apps/api/scripts/check_openapi_contract.py) |

<details>
<summary><b>How a new version goes live without downtime</b></summary>

```mermaid
stateDiagram-v2
    direction LR
    state "v1 serving" as A
    state "v1 serving, v2 building" as B
    state "v2 serving, v1 kept" as C
    [*] --> A
    A --> B: redeploy
    B --> A: export fails or parity check fails
    B --> C: v2 verified, switch
    C --> A: roll back
```

If only the ONNX check fails, the build ships without the ONNX file. Endpoints stay up during a model redeploy. Deploying a new release of the platform itself does cause a short outage.

</details>

### Tech stack

| Layer | Tools |
|---|---|
| **Machine learning** | PyTorch, torchvision, Optuna, Captum, SHAP, scikit-learn, ONNX, ONNX Runtime |
| **Backend** | Python 3.12, FastAPI, Pydantic, SQLAlchemy 2 (async), Alembic, Celery |
| **Frontend** | Next.js 16, React 19, TypeScript, Tailwind CSS 4, TanStack Query, Zustand, Monaco |
| **Data** | PostgreSQL 16, Redis 7, MinIO (S3) |
| **AI** | Claude API with a custom tool loop |
| **Infrastructure** | Docker, Ansible, nginx, GitHub Actions |
| **Observability** | Prometheus metrics, OpenTelemetry traces, Sentry |
| **Quality** | pytest, Vitest, Playwright, k6, ruff, mypy `--strict`, ESLint |

## Quick start

You need Docker with Compose v2. The first build downloads PyTorch, so it takes a while.

```sh
git clone https://github.com/Israadaassi1/ID-Torch.git
cd ID-Torch
make up       # build and start everything
```

Without `make`: `docker compose -f infra/compose.dev.yaml up --build -d`

Then open <http://localhost:3000>, create an account, and follow the tour.

| Service | URL |
|---|---|
| Web | http://localhost:3000 |
| API docs | http://localhost:8000/docs |
| Mail (Mailpit) | http://localhost:8025 |
| MinIO console | http://localhost:9001 (`studio` / `studio-secret`) |

To enable AI features, set `STUDIO_ANTHROPIC_API_KEY` in your shell before `make up`.

> [!WARNING]
> This development stack runs user and generated code without isolation. Do not expose it to people you do not trust. The production stack isolates it: see [infra/ansible/README.md](infra/ansible/README.md).

<details>
<summary><b>More stack commands</b></summary>

```sh
make logs     # follow the logs
make down     # stop, keep data
make clean    # stop and delete data
```

Without `make`:

```sh
docker compose -f infra/compose.dev.yaml logs -f
docker compose -f infra/compose.dev.yaml down       # add -v to delete data
```

The web container runs the source it was built from. For live editing of `apps/web/src`, with the stack up, run `docker compose -f infra/compose.dev.yaml watch web` and leave it running: it rebuilds web first, then copies changes in, and rebuilds again when `pnpm-lock.yaml` changes. Without it, run `make up` (or `up --build`) again to pick up web changes.

</details>

<details>
<summary><b>Develop on the host, with reload</b></summary>

You also need:

- Python 3.12 or newer
- Node 20.19+, 22.13+ or 24+
- pnpm 10 (`corepack enable`)

Do not run this next to the full stack: the ports clash and both workers would take the same jobs.

```sh
python -m pip install uv          # the pnpm scripts call `python -m uv`
pnpm install
cp apps/api/.env.example apps/api/.env
pnpm stack:up                     # infrastructure containers only
docker compose -f infra/compose.dev.yaml ps    # wait until postgres is healthy
pnpm db:migrate
```

Then one terminal each:

```sh
pnpm dev:api      # http://localhost:8000
pnpm dev:worker   # one job at a time; without it jobs stay queued
pnpm dev:beat     # scheduled tasks
pnpm dev:web      # http://localhost:3000
```

For AI features, set `STUDIO_ANTHROPIC_API_KEY` in `apps/api/.env`. `pnpm stack:down` stops the containers.

</details>

<details>
<summary><b>Run the tests</b></summary>

API tests in a throwaway container, with Docker only:

```sh
make test     # or: docker compose -f infra/compose.dev.yaml --profile test run --rm --build test
```

On the host:

```sh
pnpm stack:up && pnpm test:api    # needs postgres, redis and minio
pnpm test:ir
pnpm test:web
```

Do not run two API test processes against one Postgres server: each recreates the database `studio_test`.

Browser end-to-end test:

1. Start the host development stack (API and web), with `STUDIO_RATE_LIMIT_ENABLED=false` in `apps/api/.env`. The compose stack does not pass this variable to the API.
2. Then:

```sh
pnpm --filter web exec playwright install chromium
pnpm --filter web e2e
```

Lint and types: `pnpm lint:api`, `pnpm typecheck:api`, `pnpm lint:web`, `pnpm typecheck:web`.

After changing the API contract, follow the steps in [CLAUDE.md](CLAUDE.md). `pnpm gen:api` regenerates the web client types.

</details>

<details>
<summary><b>CI and deployment</b></summary>

- [`ci.yaml`](.github/workflows/ci.yaml): lint, types, tests, contract check, dependency audit and the browser test, on pull requests and pushes to `main`.
- [`images.yaml`](.github/workflows/images.yaml): builds and pushes images to GHCR on pushes to `main` and `v*` tags.
- [`deploy.yaml`](.github/workflows/deploy.yaml): manual deploy over SSH.

The deploy tier (Ansible, nginx, production compose, `deploy.yaml`) has never run against real hosts and has known problems. Read [docs/STATUS.md](docs/STATUS.md) before using it. See also [infra/README.md](infra/README.md) and [load/README.md](load/README.md).

</details>

### Repository layout

```
apps/web/      Next.js frontend
apps/api/      FastAPI API, WebSocket gateway, Celery workers
packages/ir/   Model IR and code <-> IR converters
infra/         compose.dev.yaml, Ansible, monitoring
load/          k6 load tests
docs/          design documents, status, technical walkthrough
```

## Skills developed

Building ID-Torch end to end meant working across machine learning, backend, frontend, security and operations. Each skill points to where it shows.

| Area | Skills | Where |
|---|---|---|
| **ML engineering** | Reproducible training, checkpoint and resume, early stopping, divergence detection, hyperparameter search | [`training/`](apps/api/src/studio_api/training/), [`hpo/`](apps/api/src/studio_api/hpo/) |
| **Model evaluation** | Significance testing across seeds, leakage detection, explainability, choosing drift measures | [`experiments/`](apps/api/src/studio_api/experiments/), [`explain/`](apps/api/src/studio_api/explain/), [`monitor/`](apps/api/src/studio_api/monitor/) |
| **MLOps** | Model registry, export with parity checks, serving, zero-downtime model updates, rollback | [`registry/`](apps/api/src/studio_api/registry/), [`deploy/`](apps/api/src/studio_api/deploy/) |
| **Compilers, in miniature** | Parsing Python source, designing an intermediate representation, shape inference, code generation | [`packages/ir/`](packages/ir/src/studio_ir/) |
| **Distributed systems** | Idempotent jobs, heartbeats, conditional updates, advisory locks, crash recovery | [`jobs/`](apps/api/src/studio_api/jobs/) |
| **Security** | Threat modelling, container hardening, token rotation, SSRF protection, role-based access | [`docs/08-security.md`](docs/08-security.md), [`auth/`](apps/api/src/studio_api/auth/) |
| **AI agents** | Typed tools, human approval, context compaction, keeping history valid across interruptions | [`agent/`](apps/api/src/studio_api/agent/) |
| **Frontend** | Realtime interfaces, typed API clients, custom SVG charts, accessibility | [`apps/web/`](apps/web/src/) |
| **Engineering practice** | Requirements to code, contract testing, migrations, CI, observability, writing down known gaps | [`docs/`](docs/README.md), [`.github/workflows/`](.github/workflows/) |

## Status

**In development.** The full loop above works today in the development stack. ID-Torch is not production-ready, and its limits are written down in [docs/STATUS.md](docs/STATUS.md). The main ones:

- **AI features** are tested with stand-in responses only. They have not yet run against the real Claude API.
- **Production deployment** is written and partly checked locally, but has never run on a real host.
- **Training is CPU only** in the shipped image. Multi-GPU training is not built.
- **Video** can be uploaded and ingested, but not trained on.
- **Only image classifiers start from pretrained weights** (ResNet-18 or ResNet-50, from ImageNet). The other templates train from scratch.

Next steps are in the [remaining roadmap](docs/11-remaining-roadmap.md).

## Read more

| Document | What is in it |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | How the code works today, and the trade-offs |
| [Technical walkthrough](docs/project-walkthrough.ipynb) | A notebook that explains the project by running its own code. Some figures predate the current serving and sandbox design |
| [docs/STATUS.md](docs/STATUS.md) | What works, what does not, what is unverified |
| [CHANGELOG.md](CHANGELOG.md) | Recent changes |
| [docs/](docs/README.md) | Product vision, requirements, and design documents |

<p align="center"><br>Built by <a href="https://github.com/Israadaassi1">Israa Daassi</a></p>
