# PyTorch Studio AI

> The intelligent operating system for building, training, deploying, and understanding PyTorch models.

An AI-native platform combining natural language, visual interfaces, and code to cover the complete ML lifecycle — datasets, model building, training, experiments, explainability, deployment, and monitoring — orchestrated by an AI engineering assistant.

**Full documentation lives in [`docs/`](docs/README.md)** — start with the [Product Vision](docs/00-product-vision.md) and the [Build Roadmap](docs/ROADMAP.md).

## Repository Layout

```
apps/
  web/        Next.js frontend (workspace UI)
  api/        FastAPI core API + realtime gateway
  workers/    Celery workers (training / analysis / build)   [Phase 1+]
packages/
  ir/         Model IR schema + code⇄IR converters           [Phase 3]
  studio-sdk/ Sandbox metrics shim                           [Phase 4]
templates/    Codegen + inference-server templates           [Phase 3+]
infra/        Compose stacks, nginx, monitoring provisioning
docs/         Product & engineering documentation
```

## Prerequisites

- Node 20+ and pnpm 9+
- Python 3.12+ and [uv](https://docs.astral.sh/uv/) (`pip install uv`)
- Docker Desktop (Compose v2)

## Quick Start (dev)

```sh
# 1. Infrastructure (Postgres, Redis, MinIO, Mailpit)
docker compose -f infra/compose.dev.yaml up -d

# 2. API — http://localhost:8000 (docs at /docs)
cd apps/api && uv sync && uv run uvicorn studio_api.main:app --reload

# 3. Web — http://localhost:3000
pnpm install && pnpm dev:web
```

Copy `apps/api/.env.example` to `apps/api/.env` before first run.

## Development Commands

| Command | What it does |
|---|---|
| `pnpm stack:up` / `pnpm stack:down` | Start/stop dev infrastructure containers |
| `pnpm dev:web` / `pnpm dev:api` | Run frontend / backend in watch mode |
| `pnpm lint:api` · `pnpm typecheck:api` · `pnpm test:api` | Python quality gates (ruff, mypy, pytest) |
| `pnpm lint:web` · `pnpm typecheck:web` · `pnpm test:web` | TypeScript quality gates |

## Status

Currently in **Phase 0–1** of the [roadmap](docs/ROADMAP.md): foundations and core platform.
