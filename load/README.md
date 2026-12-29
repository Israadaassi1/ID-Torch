# Load & performance tests (P11.2 / NFR-1, NFR-2)

Authored here so the P11.2 performance gate is reproducible. These run against a
**deployed or staging** API — not your laptop — for meaningful numbers.

## Prerequisites

- [k6](https://k6.io/docs/get-started/installation/) (`winget install k6` /
  `brew install k6` / `choco install k6`).
- A reachable API base URL with the standard stack (Postgres, Redis, MinIO) up.
- `STUDIO_RATE_LIMIT_ENABLED=false` on that API for `api-crud.js`: all virtual users
  share one token, and the default limit is 100 requests per minute.

## API CRUD latency (`k6/api-crud.js`)

Enforces the NFR-1 budgets from [docs/09-testing-strategy.md](../docs/09-testing-strategy.md) §7:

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

## WebSocket capacity (`k6/ws-fanout.js`)

Validates the NFR-2 gateway scale claim: **200 concurrent telemetry streams per
API node with < 2 s latency**. Each VU opens one socket, subscribes to a project
channel, and measures ping/pong round-trip latency while `STREAMS` sockets are
held concurrently.

| Metric | Budget |
|---|---|
| `ws_ping_rtt` p95 | < 2 s |
| `ws_errors` | 0 |
| handshake success | > 99% |

```bash
# Smoke (local, 25 streams)
k6 run -e BASE_URL=http://localhost:8000 load/k6/ws-fanout.js
# Full NFR-2 gate (reference host, 200 streams)
k6 run -e BASE_URL=https://staging.example.com -e STREAMS=200 -e DURATION=2m load/k6/ws-fanout.js
```

Because every VU subscribes to the same channel, this also fans one channel out
to `STREAMS` subscribers through Redis pub/sub.

## Still to author (operational, run outside this repo's CI)

- **Metrics ingestion**: 100 concurrent runs × 1 Hz batches without DB lag —
  needs a scenario that drives the training-telemetry ingest path.
