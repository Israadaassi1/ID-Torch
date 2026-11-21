# Monitoring (docs/10-devops-deployment.md §6)

Prometheus scrape config + alert rules for the API's `/metrics` endpoint.

- **`prometheus.yml`** — scrape jobs (`studio-api` at `:8000/metrics`, node_exporter).
- **`alerts.yml`** — alert rules over the `studio_http_*` series (loaded via `rule_files`).
- **`studio-api-dashboard.json`** — Grafana dashboard (RED + saturation) over the same series.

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

## Grafana dashboard (`studio-api-dashboard.json`)

Import it in Grafana (**Dashboards → New → Import → Upload JSON file**) and pick
your Prometheus when prompted — the datasource is a template variable, not a
hard-coded uid, so the file is portable between Grafana instances. Or drop it in
a provisioning path (`/etc/grafana/provisioning/dashboards/`).

`infra/compose.dev.yaml` does **not** run Grafana or Prometheus (it runs
Postgres, Redis, MinIO, Mailpit, api, worker, beat and web), so there is no
compose service to point at this file. Bring your own Grafana — a central one,
or `docker run --rm -p 3001:3000 grafana/grafana` alongside the dev stack.

Panels, all built from the series in the table above:

| Panel | Reads |
|---|---|
| Request rate / Error rate / p95 / In flight (stat row) | all three `studio_http_*` series |
| Request rate by route, Responses by status class | `studio_http_requests_total` |
| Latency quantiles (p50/p95/p99), Slowest routes (table) | `studio_http_request_duration_seconds_bucket` |
| In-flight requests by method | `studio_http_requests_in_progress` |
| Process CPU / memory | `process_cpu_seconds_total`, `process_resident_memory_bytes` (Linux only) |
| Scrape targets up | `up{job="studio-api"}` |

Thresholds are deliberately the same numbers as `alerts.yml` — 5% error rate,
300 ms p95 (NFR-1) — so a red panel and a firing alert never disagree.

The `$route` variable is populated from `label_values(studio_http_requests_total,
route)` and filters the per-route panels; the stat row stays unfiltered so it
always reads as the whole-service summary.

## Dashboard panels (RED / USE)

The raw queries, if you would rather build your own panels (or run
`promtool query`):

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
