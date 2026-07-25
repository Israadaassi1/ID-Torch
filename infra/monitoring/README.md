# Monitoring (docs/10-devops-deployment.md §6)

Prometheus scrape config + alert rules for the API's `/metrics` endpoint.

- **`prometheus.yml`** — scrape jobs (`studio-api` at `:8000/metrics`, node_exporter).
- **`alerts.yml`** — alert rules over the `studio_http_*` series (loaded via `rule_files`).

Point a Prometheus at these (`--config.file=prometheus.yml`), or paste the jobs
into an existing central Prometheus. `/metrics` is served on the API container's
own port and is **not** proxied publicly by nginx — scrape it on the internal
network.

## Metrics exposed by the API

| Series | Type | Labels | Meaning |
|---|---|---|---|
| `studio_http_requests_total` | counter | `method`, `route`, `status` | Requests handled. `route` is the matched **template** (`/projects/{project_id}/runs`), never the raw path — per-resource UUIDs would explode cardinality; unmatched paths fold into `route="unmatched"`. |
| `studio_http_request_duration_seconds` | histogram | `method`, `route` | Request latency; use the `_bucket` series with `histogram_quantile`. |
| `studio_http_requests_in_progress` | gauge | `method` | In-flight requests (saturation). |

The default `process_*` / `python_*` collectors are also exposed (CPU, RSS, GC)
on Linux.

## Dashboard panels (RED / USE)

Paste these into Grafana panels (or `promtool query`):

```promql
# Request rate by route
sum by (route) (rate(studio_http_requests_total[5m]))

# Error rate (5xx as a fraction of all requests)
sum(rate(studio_http_requests_total{status=~"5.."}[5m]))
  / sum(rate(studio_http_requests_total[5m]))

# p95 latency (NFR-1 budget: < 300 ms)
histogram_quantile(0.95,
  sum(rate(studio_http_request_duration_seconds_bucket[5m])) by (le))

# p50 / p99 — swap the first arg to 0.5 / 0.99

# In-flight requests (saturation)
sum(studio_http_requests_in_progress)
```

## Alerts (`alerts.yml`)

| Alert | Fires when | Severity |
|---|---|---|
| `HighApiErrorRate` | 5xx rate > 5% over 10m | warning |
| `HighApiLatencyP95` | p95 latency > 300 ms over 10m (NFR-1) | warning |
| `ApiInstanceDown` | a `studio-api` target is unreachable for 2m | critical |
| `ApiRequestsStalled` | requests in flight but zero completion rate for 5m (hang/deadlock) | critical |
