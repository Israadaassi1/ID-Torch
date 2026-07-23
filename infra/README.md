# Infrastructure

## Local dev stack — `compose.dev.yaml`

The full stack a contributor needs. From the repo root:

```bash
make up      # build images (first run) + start everything, detached
make logs    # tail logs
make down    # stop (keeps data volumes)
make clean   # stop + wipe volumes
make test    # run the backend suite in a throwaway api container
```

| Service | URL | Notes |
|---|---|---|
| web | http://localhost:3000 | Next.js dev server (`target: dev`) |
| api | http://localhost:8000/docs | FastAPI + Swagger; runs migrations on start |
| worker | — | one Celery worker on `training,analysis,build` |
| postgres | localhost:5433 | matches `settings.py` host default |
| minio | http://localhost:9001 | console; S3 API on :9000 |
| mailpit | http://localhost:8025 | catches outbound email |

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
| `studio-api` | `apps/api/Dockerfile` | `deps` → `runtime` (also runs the worker) |
| `studio-web` | `apps/web/Dockerfile` | `deps` → `dev` (compose) / `build` → `runner` (standalone prod) |

`.github/workflows/images.yaml` builds and pushes both to GHCR on merge to
`main` and on `v*` tags, with buildx GHA layer caching.

### Known heavy layer: torch/CUDA

The locked `torch` is the default CUDA build (~2 GB of `nvidia-*` wheels), so a
cold `studio-api` build downloads a lot and can time out on a throttled network.
The intended fix is a CPU-only torch for the CPU tier via a uv index (a re-lock,
tracked as a follow-up). The `studio-web` image is light and builds in ~2 min.

## Deployment (P11.4)

- **Host provisioning**: `infra/ansible/` (docker, gVisor, node_exporter,
  promtail) — see its README. Scaffolding; review before applying.
- **Rolling deploy**: `.github/workflows/deploy.yaml` bumps the image tag on a
  host and rolling-restarts behind nginx, with a `rollback` input and a
  pre-deploy migration. Requires `DEPLOY_*` secrets + a protected `prod`
  environment.
- **Prod stack**: `infra/ansible/roles/app/files/compose.prod.yaml` (registry
  images, pre-start migration job, localhost-bound app ports). `docker compose
  config`-validated.
- **Still needed**: nginx/TLS config, `NEXT_PUBLIC_API_URL` baked at web build
  time, and a real provisioning run against hosts.
