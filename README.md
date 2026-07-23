# PyTorch Studio AI

> The intelligent operating system for building, training, deploying, and understanding PyTorch models.

An AI-native platform combining natural language, visual interfaces, and code to cover the complete ML lifecycle — datasets, model building, training, experiments, explainability, deployment, and monitoring — orchestrated by an AI engineering assistant.

**Full documentation lives in [`docs/`](docs/README.md)** — start with the [Product Vision](docs/00-product-vision.md) and the [Build Roadmap](docs/ROADMAP.md).

## Repository Layout

```
apps/
  web/        Next.js frontend (workspace UI)
  api/        FastAPI core API + realtime WS gateway + Celery workers
packages/
  ir/         Model IR schema + code⇄IR converters
infra/
  compose.dev.yaml   local dev stack
  ansible/           host provisioning (docker, gVisor, nginx, observability)
  README.md          images, deploy, and prod stack
docs/         Product & engineering documentation
```

The API image also runs the Celery workers (same code, different command); see
[`infra/README.md`](infra/README.md).

## Prerequisites

- Docker Desktop (Compose v2) — required for the stack
- Node 20+ and pnpm 10+ (`corepack enable`) — for host-side web dev
- Python 3.12+ and [uv](https://docs.astral.sh/uv/) — for host-side API dev
- GNU Make (optional) — for the `make` shortcuts

## Quick Start

### Full stack in Docker (simplest)

```sh
make up      # build images + start web, api, worker, postgres, redis, minio, mailpit
make logs    # tail logs
make down    # stop
```

- web → http://localhost:3000 · api → http://localhost:8000/docs
- mailpit → http://localhost:8025 · minio console → http://localhost:9001

> First run builds the API image, which pulls PyTorch — expect a large,
> slow initial download. AI features degrade gracefully without a key; export
> `STUDIO_ANTHROPIC_API_KEY` before `make up` to enable them.

### Host dev with hot reload (api/web on the host)

```sh
# Infra only, in Docker:
docker compose -f infra/compose.dev.yaml up -d postgres redis minio minio-init mailpit
cp apps/api/.env.example apps/api/.env

pnpm install
pnpm dev:api   # http://localhost:8000
pnpm dev:web   # http://localhost:3000
```

## Development Commands

| Command | What it does |
|---|---|
| `make up` / `make down` / `make test` | Full Docker stack up/down; backend suite in a container |
| `pnpm stack:up` / `pnpm stack:down` | Start/stop dev infrastructure containers |
| `pnpm dev:web` / `pnpm dev:api` | Run frontend / backend in watch mode |
| `pnpm lint:api` · `pnpm typecheck:api` · `pnpm test:api` | Python gates (ruff, mypy, pytest) |
| `pnpm lint:web` · `pnpm typecheck:web` · `pnpm test:web` | TypeScript gates (eslint, tsc, vitest) |
| `pnpm gen:api` | Regenerate the typed API client from the OpenAPI schema |

## CI/CD

- `.github/workflows/ci.yaml` — lint, typecheck, and tests (api + web) on every PR.
- `.github/workflows/images.yaml` — build & push images to GHCR on merge / tags.
- `.github/workflows/deploy.yaml` — rolling deploy with pre-deploy migration + rollback.

See [`infra/README.md`](infra/README.md) and [`infra/ansible/README.md`](infra/ansible/README.md) for the deploy path. Load/perf gates live in [`load/`](load/README.md).

## Status

All roadmap phases (**P0–P11**) are implemented — see the [roadmap](docs/ROADMAP.md).
The application and test suites run green locally; the deploy tier (Ansible,
nginx, prod compose, `deploy.yaml`) is in place and validated but is scaffolding
until run against real hosts.
