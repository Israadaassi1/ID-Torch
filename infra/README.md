# Infrastructure

## Local dev stack — `compose.dev.yaml`

The full stack a contributor needs. From the repo root:

```bash
make up      # build images (first run) + start everything, detached
make logs    # tail logs
make down    # stop (keeps data volumes)
make clean   # stop + wipe volumes
make test    # run the backend suite in a throwaway test container
```

Without `make`, run the same commands as
`docker compose -f infra/compose.dev.yaml up --build -d`, `... logs -f`,
`... down`, and `... --profile test run --rm --build test`.

`make test` builds the `test` image target (runtime + dev dependencies). It
creates and drops only the `studio_test` database and uses redis db 15, so dev
data is left alone. It shares the dev MinIO and may add objects to its buckets.

### Host development (api and worker outside Docker)

```bash
pnpm stack:up     # postgres, redis, minio, minio-init, mailpit only
pnpm db:migrate   # once postgres is healthy; repeat after pulling migrations
pnpm dev:api
pnpm dev:worker   # without it, jobs stay queued
pnpm dev:beat     # scheduled tasks
pnpm dev:web
```

`dev:worker` uses `--pool solo` on every platform because Celery's default
prefork pool does not work on Windows. It runs one job at a time.
Do not run it alongside the full stack: both would consume the same queues.

| Service | URL | Notes |
|---|---|---|
| web | http://localhost:3000 | Next.js dev server (`target: dev`). No source mount: for live editing run `docker compose -f infra/compose.dev.yaml watch web` |
| api | http://localhost:8000/docs | FastAPI + Swagger; runs migrations on start; worker and beat wait for its healthcheck |
| worker | — | one Celery worker on `training,analysis,build` |
| beat | — | the Celery beat process — fires every scheduled task in `jobs/celery_app.py`'s `beat_schedule` (drift checks, job reaper, project purge, daily DB backups, R1.4). Without it running somewhere, those features are wired up but never actually fire — this was missing from both compose files until 2026-10-12. |
| postgres | localhost:5433 | matches `settings.py` host default |
| minio | http://localhost:9001 | console; S3 API on :9000 |
| mailpit | http://localhost:8025 | catches outbound email (SMTP on :1025; compose points api/worker/beat at it) |

AI features degrade gracefully without a key. To exercise them, export
`STUDIO_ANTHROPIC_API_KEY` before `make up` — it is passed through to api/worker.

`minio-init` creates the buckets (`storage/service.py` `BUCKETS`) and gates
api/worker on MinIO readiness; the api container runs `alembic upgrade head`
before serving.

## Images

Built from the repo root (both need it — `studio-ir` is a path dep of the API,
and the web app is a pnpm workspace member):

| Image | Dockerfile | Targets |
|---|---|---|
| `studio-api` | `apps/api/Dockerfile` | `deps` → `runtime` (also runs the worker); `test` adds dev dependencies |
| `studio-web` | `apps/web/Dockerfile` | `deps` → `dev` (compose) / `build` → `runner` (standalone prod) |

`.github/workflows/images.yaml` builds and pushes both to GHCR on merge to
`main` and on `v*` tags, with buildx GHA layer caching.

### torch is CPU-only

`torch` is pinned to the PyTorch CPU index (`apps/api/pyproject.toml`), so the
`studio-api` image carries the ~116 MB CPU wheel instead of ~2 GB of CUDA
wheels. GPU workers are a separate image (out of scope here).

## Observability (docs/10 §6)

- The API exposes Prometheus metrics at **`GET /metrics`** (root path — not
  proxied publicly by nginx; scrape the api container directly).
- `monitoring/prometheus.yml` — scrape config for the API + node_exporter.
- `monitoring/alerts.yml` — alert rules over `studio_http_*` (5xx rate, p95
  latency vs NFR-1, instance-down).

## Deployment (P11.4)

- **Host provisioning**: `infra/ansible/` (docker, gVisor, node_exporter,
  promtail) — see its README. Scaffolding; review before applying.
- **Deploy**: `.github/workflows/deploy.yaml` bumps the image tag on the one
  host, migrates and recreates `api`, `web`, `worker` and `beat`, with a
  `rollback` input. Requires `DEPLOY_*` secrets + a protected `prod` environment.
- **Prod stack**: `infra/ansible/roles/app/files/compose.prod.yaml`, single host
  only (registry images, bucket and migration jobs, localhost-bound ports).
- **Object storage endpoints**: the API uses `STUDIO_S3_ENDPOINT` (internal,
  e.g. `minio:9000`) for server-side ops and `STUDIO_S3_PUBLIC_ENDPOINT` (the
  browser-reachable URL) to presign upload/download URLs. Set the public one in
  prod (nginx serves it on its own host name). MinIO's default CORS allows the
  browser upload and exposes `ETag`.
- **Never run against real hosts.** Known problems are listed in
  [docs/STATUS.md](../docs/STATUS.md).
- **Still needed**: DNS and TLS certs, `NEXT_PUBLIC_API_URL` baked at web build
  time, and a real provisioning run against a host.
