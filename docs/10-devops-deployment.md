# PyTorch Studio AI — DevOps, Environments & Deployment

| Field    | Value                                                                                                            |
|----------|------------------------------------------------------------------------------------------------------------------|
| Document | DevOps / CI-CD / Operations                                                                                      |
| Version  | 1.0                                                                                                              |
| Date     | 2026-07-12                                                                                                       |
| Related  | [02-architecture.md](02-architecture.md), [03-tech-stack.md](03-tech-stack.md), [08-security.md](08-security.md) |

---

## 1. Environments

| Env         | Purpose                | Infra                                                                                                                                                          | Data                          |
|-------------|------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| **dev**     | local development      | Docker Compose (`infra/compose.dev.yaml`): Postgres, Redis, MinIO, Mailpit, api (reload), web (dev server), 1 CPU worker; optional GPU worker if host has CUDA | seeded fixtures (`make seed`) |
| **staging** | pre-release validation | single VM (or small pair) mirroring prod topology; mocked-Claude profile switchable to live                                                                    | anonymized synthetic data     |
| **prod**    | users                  | see §4                                                                                                                                                         | real                          |

Dev on Windows: everything runs in Docker/WSL2; no host-native services required. `make up` / `make down` / `make test` are the only commands a new contributor needs.

## 2. CI (GitHub Actions)

Pipelines (paths-filtered so only affected apps run):

```
pr.yaml
 ├─ lint+typecheck (ruff, mypy, eslint, tsc)          ~2 min
 ├─ unit+component tests (pytest, vitest)             ~3 min
 ├─ api integration (testcontainers)                  ~4 min
 ├─ openapi contract diff + generated-client check
 ├─ security: gitleaks, pip-audit, pnpm audit, semgrep
 └─ build check: docker build all images (cache-mounted)

main.yaml (on merge)
 ├─ everything above
 ├─ E2E (Playwright vs compose stack, mocked Claude)
 ├─ image build+push → registry (tags: sha + branch)
 └─ deploy → staging (auto)

nightly.yaml
 ├─ full worker integration (CPU training jobs)
 ├─ AI live evals (see testing strategy §5)
 ├─ trivy scans of all images + base-image rebuild check
 └─ E2E live-Claude profile (weekly)

release.yaml (tag v*)
 ├─ release gates checklist (testing strategy §8)
 └─ deploy → prod (manual approval environment)
```

Conventions: trunk-based development, short-lived branches, squash merges, Conventional Commits (feeds changelog), every PR references SRS requirement IDs.

## 3. Images & Artifacts

| Image                            | Contents                                                                                      | Built                                        |
|----------------------------------|-----------------------------------------------------------------------------------------------|----------------------------------------------|
| `studio-web`                     | Next.js standalone build behind node                                                          | per merge                                    |
| `studio-api`                     | FastAPI + gateway                                                                             | per merge                                    |
| `studio-worker-cpu`              | Celery + analysis deps                                                                        | per merge                                    |
| `studio-worker-gpu`              | Celery + CUDA + PyTorch                                                                       | per merge (heavy layers cached)              |
| `studio-runtime:pt{ver}-cu{ver}` | **sandbox base** — PyTorch, torchvision/audio, timm, transformers, torchmetrics, captum, shap | weekly rebuild + on-demand; pinned by digest |
| `studio-serving-{cpu,gpu}`       | inference server base                                                                         | weekly                                       |

All images: multi-stage builds, non-root, SBOM generated (syft), scanned (trivy) with severity gate.

## 4. Production Topology (v1.0)

```
                    ┌─ DNS / TLS (Let's Encrypt) ─┐
                    ▼                             ▼
            [ nginx: app + api ]        [ nginx: serving plane ]
                    │                             │
   ┌────────────────┼──────────────┐    per-endpoint containers
   ▼                ▼              ▼    (separate host/network)
 web (×2)        api (×2)     gateway(ws)
                    │
     ┌──────────────┼───────────────────────┐
     ▼              ▼                       ▼
 Postgres 16    Redis 7               MinIO (4-disk)
 (primary +     (persistence on)      (versioning on)
  streaming
  replica)
                    ▲
        ┌───────────┴───────────┐
        ▼                       ▼
 worker-cpu hosts (×N)   worker-gpu hosts (×N, CUDA)
```

- Hosts provisioned by Ansible playbooks in `infra/ansible/` (docker, gVisor, node exporter, log shipping); services run as Compose stacks per host with systemd units.
- Scale-up path (documented, not built): Kubernetes manifests skeleton in `infra/k8s/` — see architecture §6.

## 5. Deployment Process

- **API/web/workers**: image tag bump → `deploy.yaml` workflow → rolling restart behind nginx (api ×2 allows zero-downtime); workers drain (Celery warm shutdown: finish current job, requeue rest).
- **DB migrations**: Alembic runs as a pre-deploy job; rules — additive first, two-phase for destructive changes (deploy N makes code tolerant, deploy N+1 drops), never long-locking DDL in peak hours (use `CONCURRENTLY`).
- **Rollback**: previous image tags retained; `deploy.yaml --rollback` redeploys prior tag; migrations are forward-only, so rollback target must be migration-compatible (enforced by the two-phase rule).
- **User-model endpoints** (product feature) deploy via the build worker pipeline, independent of platform releases (architecture §3.4).

## 6. Observability Stack

| Concern    | Tooling                                                                        | Notes                                                                                                                         |
|------------|--------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| Metrics    | Prometheus (+ node/postgres/redis exporters, cadvisor, DCGM exporter for GPUs) | scrape API, workers, gateway, serving plane                                                                                   |
| Dashboards | Grafana (provisioned as code in `infra/grafana/`)                              | API latency, queue depths, GPU utilization/temp, WS connections, AI token spend, cache hit rate, per-endpoint serving metrics |
| Alerts     | Alertmanager → email/Slack                                                     | API 5xx rate, p95 breach, queue backlog age, GPU host down, disk >80%, cert expiry, AI eval regression, refresh-token reuse   |
| Logs       | JSON to stdout → Loki (promtail)                                               | request IDs correlate API↔worker↔sandbox                                                                                      |
| Traces     | OpenTelemetry → Tempo                                                          | API→Celery span links                                                                                                         |
| Errors     | Sentry (web + api + workers)                                                   | release-tagged                                                                                                                |

SLOs: control-plane availability 99.5%/mo; API p95 < 300ms; telemetry latency < 2s. Error budgets reviewed monthly.

## 7. Backup & DR

- Postgres: nightly `pg_dump` + WAL archiving (PITR); restores rehearsed quarterly against staging.
- MinIO: versioning + nightly sync to secondary storage; lifecycle rules per retention table ([04-data-model.md](04-data-model.md) §5).
- Redis: RDB snapshots (queue loss tolerable — jobs are idempotent and re-enqueueable from `jobs` table reconciliation).
- Config/infra: everything as code in repo; secrets in the secret store with documented restore.
- Targets: RPO 24h (1h for Postgres via WAL), RTO 4h.

## 8. Runbooks (maintained in `infra/runbooks/`)

`api-down`, `queue-backlog`, `gpu-host-failure`, `db-failover`, `minio-disk-replace`, `sandbox-violation-incident`, `key-rotation`, `anthropic-outage` (degrade mode: AI features disabled banner, core platform keeps working), `quota-abuse`.

Degrade-mode principle: **the platform must remain usable for non-AI workflows when the AI provider is down** — training, monitoring, registry, and deploys have no AI dependency in their critical paths.

## 9. Cost Guardrails

- GPU workers: autoscale-by-queue-depth script (v1.0: manual add/remove documented); idle GPU host alarm after 2h.
- AI spend: daily budget alarm on `ai_usage` aggregates; per-user quotas enforced in-app (NFR-7).
- Storage: lifecycle rules + per-project quota enforcement; largest-objects report weekly.
