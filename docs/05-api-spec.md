# PyTorch Studio AI — API Specification

| Field           | Value                                                                                                     |
|-----------------|-----------------------------------------------------------------------------------------------------------|
| Document        | REST + WebSocket API                                                                                      |
| Version         | 1.0                                                                                                       |
| Base URL        | `/api/v1`                                                                                                 |
| Auth            | `Authorization: Bearer <JWT access token>` or `X-API-Key`                                                 |
| Source of truth | FastAPI OpenAPI schema (this doc defines the contract shape; generated schema wins on field-level detail) |
| Related         | [04-data-model.md](04-data-model.md), [06-ai-agent-spec.md](06-ai-agent-spec.md)                          |

---

## 1. Conventions

- JSON everywhere; `snake_case` fields; timestamps ISO 8601 UTC.
- Errors: `{ "error": { "code": "string", "message": "human readable", "details": {...} } }` with proper HTTP status. Codes are stable and documented.
- Pagination: `?cursor=<opaque>&limit=<n≤100>` → `{ "items": [...], "next_cursor": "..."|null }`.
- Mutations accept `Idempotency-Key` header.
- All project-scoped routes enforce RBAC (FR-1.3): `viewer` = GET only; `editor` += mutations except member/stage/deploy-prod actions; `admin` += those; `owner` += delete project.
- Rate limits: 100 req/min per user default; AI endpoints 20 req/min; `429` with `Retry-After`.

## 2. REST Endpoints

### 2.1 Auth & Users
```
POST   /auth/register                 {email, password, name}
POST   /auth/login                    {email, password} → {access_token, refresh_token}
POST   /auth/refresh                  {refresh_token} → rotated pair
POST   /auth/logout
GET    /auth/oauth/{provider}/start   provider ∈ github|google (redirect)
GET    /auth/oauth/{provider}/callback
GET    /me
PATCH  /me                            {name?, avatar_url?, learning_mode_default?}
GET    /me/api-keys | POST /me/api-keys | DELETE /me/api-keys/{id}
GET    /me/notifications | POST /me/notifications/{id}/read
GET    /me/usage                      quotas + consumption (storage, gpu_hours, ai_tokens)
```

### 2.2 Projects & Collaboration
```
GET    /projects | POST /projects | GET /projects/{id} | PATCH /projects/{id} | DELETE /projects/{id}
GET    /projects/{id}/members | POST .../members (invite) | PATCH .../members/{user_id} | DELETE .../members/{user_id}
POST   /invitations/{token}/accept
GET    /projects/{id}/activity        cursor-paginated activity feed
GET    /projects/{id}/comments?target_type=&target_id=
POST   /projects/{id}/comments        {target_type, target_id, anchor?, body_md, parent_id?}
PATCH  /comments/{id}                 resolve/edit
```

### 2.3 Datasets
```
GET    /projects/{id}/datasets | POST /projects/{id}/datasets     {name, modality, source, source_ref?}
GET    /datasets/{id} | DELETE /datasets/{id}
POST   /datasets/{id}/upload-sessions            {total_bytes, filename} → {session_id, part_urls[] (presigned)}
POST   /upload-sessions/{id}/complete            → creates dataset_version (status=processing) + analysis job
GET    /datasets/{id}/versions | GET /dataset-versions/{id}
GET    /dataset-versions/{id}/analysis           summary, findings, report_md, viz_manifest
GET    /dataset-versions/{id}/viz/{chart_key}    presigned redirect to precomputed chart payload
POST   /dataset-versions/{id}/splits             {train:{fraction,seed}|{manifest}, val:…, test:…} → new version
GET    /dataset-versions/{id}/samples?split=&offset=&limit=   sample preview (presigned thumbnails for images)
```

### 2.4 Models & Codegen
```
GET    /projects/{id}/models | POST /projects/{id}/models        {name, task, template?}
GET    /models/{id} | DELETE /models/{id}
GET    /models/{id}/versions | GET /model-versions/{id}
PUT    /models/{id}/code                {files: [{path, content}]} → parses → new version {ir?, shape_report}
PUT    /models/{id}/ir                  {ir} → codegen → new version
POST   /models/{id}/generate            {instruction, dataset_version_id?} → returns plan (agent path)
GET    /model-versions/{id}/files | GET /model-versions/{id}/files/{path}
GET    /model-versions/{id}/shape-report
GET    /layer-explainers/{layer_type}   learning mode content (FR-17)
```

### 2.5 Runs, Metrics, HPO
```
POST   /projects/{id}/runs             {model_version_id, dataset_version_id, config, name?, seed?}
GET    /projects/{id}/runs?status=&model_id=&q=          list/search
GET    /runs/{id} | DELETE /runs/{id}
POST   /runs/{id}/stop | POST /runs/{id}/pause | POST /runs/{id}/resume
GET    /runs/{id}/metrics?split=&name=&after_step=&downsample=   time series (downsampled server-side)
GET    /runs/{id}/logs?after_seq=
GET    /runs/{id}/artifacts | GET /artifacts/{id}/download        (presigned)
GET    /runs/{id}/diagnosis            AI diagnosis for failed runs (FR-9)
POST   /runs/{id}/reproduce            → new run with identical snapshot/config/seed (FR-8.5)
POST   /runs/compare                   {run_ids: [...]} → config diff + metric deltas + AI narrative

POST   /projects/{id}/hpo-studies      {model_id, objective, search_space?|auto, algorithm?, max_trials}
GET    /hpo-studies/{id} | POST /hpo-studies/{id}/stop
GET    /hpo-studies/{id}/trials
POST   /hpo-studies/{id}/promote-best  → creates full training run
```

### 2.6 Explainability
```
POST   /model-versions/{id}/explain    {method: gradcam|saliency|shap|attention|embeddings, checkpoint_ref,
                                        sample_refs|dataset_version_id, params?} → job
GET    /explanations/{job_id}          result manifest (image overlays / shap payloads / projection coords)
POST   /registry-versions/{id}/predict-inspect   {input} → prediction + confidence + applicable explanations
```

### 2.7 Registry & Deployments
```
GET    /projects/{id}/registry | POST /projects/{id}/registry      {name, description}
POST   /registry/{id}/versions          {run_id, checkpoint_artifact_id} → immutable version
GET    /registry/{id}/versions | GET /registry-versions/{id}
POST   /registry-versions/{id}/stage    {stage} (production may require approval per project settings)
GET    /registry-versions/{id}/download (presigned checkpoint)

POST   /projects/{id}/deployments       {registry_version_id, target, runtime, config}
GET    /projects/{id}/deployments | GET /deployments/{id}
POST   /deployments/{id}/rollback | POST /deployments/{id}/stop | DELETE /deployments/{id}
POST   /deployments/{id}/keys | DELETE /endpoint-keys/{id}
GET    /deployments/{id}/builds | GET /deployment-builds/{id}/log
GET    /deployments/{id}/bundle         self-host bundle (presigned zip)
GET    /deployments/{id}/metrics?window=
GET    /deployments/{id}/drift-reports | GET /drift-reports/{id}
GET    /projects/{id}/alerts | POST /alerts/{id}/ack
```

Deployed endpoints themselves (serving plane, separate host/path):
```
POST   {endpoint_base}/predict          auth: X-Endpoint-Key
GET    {endpoint_base}/health
GET    {endpoint_base}/metadata         signature, model name/version, runtime
GET    {endpoint_base}/docs             OpenAPI UI
```

### 2.8 AI Conversations & Plans
```
GET    /projects/{id}/conversations | POST /projects/{id}/conversations
GET    /conversations/{id}/messages?cursor=
POST   /conversations/{id}/messages     {content} → 202; assistant reply streams over WS (see §3)
POST   /conversations/{id}/interrupt
GET    /plans/{id}
POST   /plans/{id}/approve              {step_ids?: [...]}    all or per-step (FR-2.3)
POST   /plans/{id}/reject
PATCH  /plans/{id}/steps/{step_id}      edit tool_args before approval
```

### 2.9 Documents & Search
```
POST   /projects/{id}/documents/generate   {kind, target_id?} → job
GET    /projects/{id}/documents | GET /documents/{id} | GET /documents/{id}/export?format=md|pdf
PATCH  /documents/{id}/pins
GET    /projects/{id}/search?q=            unified search (datasets, runs, models, docs)
POST   /projects/{id}/nl-query             {question} → structured result (agent-translated, FR-8.4)
```

### 2.10 Jobs (generic)
```
GET    /jobs/{id}                       status/progress/error
POST   /jobs/{id}/cancel
```

## 3. WebSocket Protocol

```
GET /api/v1/ws/ticket                   → {ticket}          (REST, authenticated)
WSS /ws?ticket=...                      single multiplexed socket per client
```

Client → server frames:
```json
{ "op": "subscribe",   "channels": ["project:UUID", "run:UUID", "conv:UUID", "endpoint:UUID"] }
{ "op": "unsubscribe", "channels": [...] }
{ "op": "ping" }
```

Server → client frames — all share the envelope `{ "channel": "...", "event": "...", "data": {...}, "ts": "..." }`.

| Channel         | Events (`event`)                                                                                         | `data` payload                                                                                   |
|-----------------|----------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| `project:{id}`  | `activity`, `entity.updated`, `presence`, `alert`                                                        | activity row; `{entity, id, patch?}` for TanStack cache sync; presence list                      |
| `run:{id}`      | `metrics`, `log`, `status`, `diagnosis`                                                                  | `{step, split, values:{loss:…, acc:…}}` batched ≤1 Hz; log lines; status transitions             |
| `conv:{id}`     | `message.start`, `message.delta`, `message.tool_use`, `message.done`, `plan.created`, `plan.step_update` | deltas carry `{text}`; tool_use carries `{tool, summary}`; plan events carry plan/step snapshots |
| `endpoint:{id}` | `metrics`, `status`, `drift`                                                                             | rolled-up serving metrics; health transitions                                                    |

Reconnect contract: client resubscribes, then backfills via REST (`after_step`, `after_seq`, `cursor`) — events are fire-and-forget, REST is the source of truth.

## 4. Error Codes (stable subset)

| Code                       | HTTP| Meaning                                                                     |
|----------------------------|-----|-----------------------------------------------------------------------------|
| `auth.invalid_credentials` | 401 |                                                                             |
| `auth.token_expired`       | 401 | refresh flow                                                                |
| `rbac.forbidden`           | 403 | role insufficient                                                           |
| `quota.exceeded`           | 402 | storage / gpu_hours / ai_tokens; details name the quota                     |
| `resource.not_found`       | 404 |                                                                             |
| `resource.conflict`        | 409 | version conflicts, duplicate names                                          |
| `validation.failed`        | 422 | Pydantic detail passthrough                                                 |
| `plan.not_approved`        | 409 | execution attempted on unapproved plan                                      |
| `run.not_pausable`         | 409 | invalid state transition                                                    |
| `sandbox.failed`           | 502 | sandbox infrastructure error (vs. user code error, reported in run.failure) |
| `ai.overloaded`            | 503 | upstream AI provider throttling; retryable                                  |
| `rate.limited`             | 429 | with `Retry-After`                                                          |
```
