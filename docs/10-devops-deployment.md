# ID-Torch — DevOps, Environments & Deployment

> **Mostly design, written 2026-07-12.** The deploy tier has never run against real hosts. See [infra/README.md](../infra/README.md) and [STATUS.md](STATUS.md).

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
| **dev**     | local development      | Docker Compose (`infra/compose.dev.yaml`): Postgres, Redis, MinIO, Mailpit, api (reload), web (dev server), 1 CPU worker, beat | created by hand               |
| **staging** | pre-release validation | single VM (or small pair) mirroring prod topology; mocked-Claude profile switchable to live                                                                    | anonymized synthetic data     |
| **prod**    | users                  | see §4                                                                                                                                                         | real                          |

The full stack runs in Docker: `make up` / `make down` / `make test`. For host development with reload see the [root README](../README.md).

## 2. CI (GitHub Actions)

Planned pipelines. **Today** there are three workflows: `ci.yaml` (api, web and browser-test jobs), `images.yaml` (build, push, Trivy report) and `deploy.yaml` (manual). Nothing deploys automatically.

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
| `studio-api:dev`                 | **sandbox base** (default of `STUDIO_SANDBOX_IMAGE`): the API image, CPU-only PyTorch         | built by compose                             |
| `studio-serving-{cpu,gpu}`       | inference server base                                                                         | weekly                                       |

Built today: `studio-api` (also runs worker and beat) and `studio-web`. The other rows are plans. Trivy only reports; no SBOM step exists.

## 4. Production Topology (v1.0)

Target topology. The shipped `compose.prod.yaml` is a single-host stack with one of each service and no serving plane.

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
- Scale-up path (not built): Kubernetes; see architecture §6.

## 5. Deployment Process

- **API/web/workers**: image tag bump → `deploy.yaml` workflow → `docker compose up -d` for `sandbox-broker`, `api`, `web`, `worker`, `beat` on the single host. One `api` container, so not zero-downtime.
- **DB migrations**: Alembic runs as a pre-deploy job; rules — additive first, two-phase for destructive changes (deploy N makes code tolerant, deploy N+1 drops), never long-locking DDL in peak hours (use `CONCURRENTLY`).
- **Rollback**: previous image tags retained; the `rollback` input of `deploy.yaml` redeploys a prior tag without migrating; migrations are forward-only, so rollback target must be migration-compatible (enforced by the two-phase rule).
- **User-model endpoints** (product feature) deploy via the build worker pipeline, independent of platform releases (architecture §3.4).

## 6. Observability Stack

**Today:** the API serves `/metrics`, logs JSON, and can send to Sentry and an OTLP endpoint when configured; `infra/monitoring/` has a scrape config, alert rules and a dashboard. No Prometheus, Grafana, Loki or Tempo is deployed by this repository. The table is the target.

| Concern    | Tooling                                                                        | Notes                                                                                                                         |
|------------|--------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| Metrics    | Prometheus (+ node/postgres/redis exporters, cadvisor, DCGM exporter for GPUs) | scrape API, workers, gateway, serving plane                                                                                   |
| Dashboards | Grafana (dashboard file: `infra/monitoring/studio-api-dashboard.json`)                              | API latency, queue depths, GPU utilization/temp, WS connections, AI token spend, cache hit rate, per-endpoint serving metrics |
| Alerts     | Alertmanager → email/Slack                                                     | API 5xx rate, p95 breach, queue backlog age, GPU host down, disk >80%, cert expiry, AI eval regression, refresh-token reuse   |
| Logs       | JSON to stdout → Loki (promtail)                                               | request IDs correlate API↔worker↔sandbox                                                                                      |
| Traces     | OpenTelemetry → Tempo                                                          | API→Celery span links                                                                                                         |
| Errors     | Sentry (web + api + workers)                                                   | release-tagged                                                                                                                |

SLOs: control-plane availability 99.5%/mo; API p95 < 300ms; telemetry latency < 2s. Error budgets reviewed monthly.

## 7. Backup & DR

- **Postgres: done (R1.4, 2026-10-12).** Daily `pg_dump -Fc` via Celery beat (`studio_api/backups/scheduler.py`, 03:30), uploaded to the `backups` bucket, 30-day retention pruned by the same task (`studio_api/backups/service.py`). Restore via `scripts/restore_db.py` — see the runbook below. **Not done:** WAL archiving / PITR (this gets RPO ≈24h, not the 1h the target below describes — the pg_dump approach alone can't do better; WAL shipping is a separate, larger piece of infrastructure this round didn't build).
- **MinIO: versioning done (R1.4, 2026-10-12)** — the `minio-init` job in both compose files enables versioning on every bucket (`storage/service.py::ensure_buckets` is only called by a test). Where it is on, an overwrite or an app-level delete is recoverable, not a nightly sync target. **Not done:** sync to secondary storage and lifecycle rules (expiring old versions) — versioning alone grows storage unboundedly without a lifecycle policy; flagging this as the natural next step rather than silently leaving it out of scope.
- Redis: RDB snapshots (queue loss tolerable — jobs are idempotent and re-enqueueable from `jobs` table reconciliation). The production compose runs Redis with append-only persistence; no snapshots are copied off the host.
- Config/infra: everything as code in repo; secrets in the secret store with documented restore. **Not done** — no secret-store integration exists yet.
- Targets: RPO 24h (1h for Postgres via WAL — not met; see above), RTO 4h (not measured on a realistic database size; see the rehearsals below).

### Restore rehearsal runbook

1. Confirm there's at least one backup: list the `backups` bucket under `db/` (`storage.list_keys("backups", "db/")` or via the MinIO console) and pick the newest key, or just pass `--latest`.
2. Stand up a scratch Postgres instance nobody else uses — never rehearse directly against a shared or production database.
3. Run `python scripts/restore_db.py --latest --target-url postgresql://studio:studio@<scratch-host>:<port>/<scratch-db> --yes` from `apps/api`.
4. Verify the restored data: row counts on a couple of core tables (`users`, `projects`, `runs`) are non-zero and roughly match what the source database had at backup time.
5. Record the rehearsal date and result (pass/fail, time taken) — this is what turns RTO from a target into a measured number.
6. Tear down the scratch instance.

**Client/server version note:** the image's `pg_restore` is 17 (Debian's `postgresql-client`) while the server is 16, so a successful restore reports one error, `unrecognized configuration parameter "transaction_timeout"`, and `pg_restore` exits 1. `scripts/restore_db.py` tolerates exactly that one error and fails on any other.

**Rehearsal record:**

- 2026-12-26: pg client 17.12 against server 16.14. Restored counts matched: 3 users, 3 projects, 4 runs, 5552 metric rows. The dump and restore commands were run directly, not through `run_daily_backup` and `scripts/restore_db.py`.
- 2026-12-27, through the product's own path: the worker ran the `studio.daily_db_backup` task and uploaded the dump, then `scripts/restore_db.py --latest` restored it into an empty Postgres 16. Exit code 0; all 41 tables matched the source in row count and content checksum. The restore took 3 seconds on a small development database, which says nothing about a large one.

## 8. Runbooks (planned; none written yet)

`api-down`, `queue-backlog`, `gpu-host-failure`, `db-failover`, `minio-disk-replace`, `sandbox-violation-incident`, `key-rotation`, `anthropic-outage` (degrade mode: AI features disabled banner, core platform keeps working), `quota-abuse`.

Degrade-mode principle: **the platform must remain usable for non-AI workflows when the AI provider is down** — training, monitoring, registry, and deploys have no AI dependency in their critical paths.

## 9. Cost Guardrails

- GPU workers: autoscale-by-queue-depth script (v1.0: manual add/remove documented); idle GPU host alarm after 2h.
- AI spend: daily budget alarm on `ai_usage` aggregates; per-user quotas enforced in-app (NFR-7).
- Storage: lifecycle rules + per-project quota enforcement; largest-objects report weekly.
