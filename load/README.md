# Load & performance tests (P11.2 / NFR-1, NFR-2)

Authored here so the P11.2 performance gate is reproducible. These run against a
**deployed or staging** API — not your laptop — for meaningful numbers.

## Prerequisites

- [k6](https://k6.io/docs/get-started/installation/) (`winget install k6` /
  `brew install k6` / `choco install k6`).
- A reachable API base URL with the standard stack (Postgres, Redis, MinIO) up.

## API CRUD latency (`k6/api-crud.js`)

Enforces the NFR-1 budgets from [docs/09-testing-strategy.md](../docs/09-testing-strategy.md) §8:

| Class | Budget |
|---|---|
| CRUD read endpoints | p95 < 300 ms |
| Aggregate/analytics | p95 < 1 s |
| Error rate | < 1% |

Smoke run (local, modest rate):

```bash
k6 run -e BASE_URL=http://localhost:8000 load/k6/api-crud.js
```

Full NFR-1 gate (on the reference host — 200 RPS sustained):

```bash
k6 run -e BASE_URL=https://staging.example.com -e TARGET_RPS=200 -e DURATION=2m load/k6/api-crud.js
```

The run fails (non-zero exit) if any threshold is breached, so it can gate a
release pipeline. `setup()` provisions one user + project; every virtual user
reuses that token and hits weighted CRUD reads plus the activity feed.

## Still to author (operational, run outside this repo's CI)

- **WS fanout** (NFR-2): 200 concurrent telemetry streams per gateway node with
  < 2 s latency — needs a k6 `ws` scenario or a dedicated harness.
- **Metrics ingestion**: 100 concurrent runs × 1 Hz batches without DB lag.
