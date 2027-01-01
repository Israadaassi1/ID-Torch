# ID-Torch — API Specification

| Field           | Value                                                                                                     |
|-----------------|-----------------------------------------------------------------------------------------------------------|
| Document        | REST + WebSocket API                                                                                      |
| Version         | 1.0                                                                                                       |
| Base URL        | `/api/v1`                                                                                                 |
| Auth            | `Authorization: Bearer <JWT access token or project API key (psa_…)>`                                     |
| Source of truth | FastAPI OpenAPI schema (this doc defines the contract shape; generated schema wins on field-level detail) |
| Related         | [04-data-model.md](04-data-model.md), [06-ai-agent-spec.md](06-ai-agent-spec.md)                          |

---

## 1. Conventions

- JSON; `snake_case` fields; timestamps ISO 8601 UTC.
- Errors: `{ "error": { "code": "string", "message": "human readable", "details": {...} } }` with a matching HTTP status.
- Pagination: cursor-based on the activity feed (`cursor`, `limit` → `items`, `next_cursor`); logs use `after_seq`.
- Roles: `viewer`, `editor`, `admin`, `owner`. Non-members get 404.
- Rate limits: 300 requests/min per user, 10/min per IP on sign-in, sign-up and OAuth; `/auth/refresh` and `/auth/logout`: 10/min per refresh token and 300/min per IP; `429` with `Retry-After`.
- `Idempotency-Key` is not implemented.

## 2. REST Endpoints

### 2.1 Auth, users, projects
```
POST   /auth/register | /auth/login | /auth/refresh | /auth/logout
GET    /auth/oauth/{github,google}/login | /auth/oauth/{github,google}/callback
GET    /me | PATCH /me
GET    /projects | POST /projects | GET, PATCH, DELETE /projects/{id}
PATCH  /projects/{id}/settings | GET /projects/{id}/settings/history | GET /projects/{id}/usage
GET    /projects/{id}/members | POST (invite) | PATCH, DELETE .../members/{user_id}
POST   /invitations/{token}/accept
GET    /projects/{id}/api-keys | POST | POST .../api-keys/{key_id}/revoke
GET    /projects/{id}/activity | GET /projects/{id}/presence
GET    /projects/{id}/comments | POST | POST .../comments/summarize
POST   /comments/{id}/resolve
```

### 2.2 Datasets
```
GET    /projects/{id}/datasets | POST {name, source: upload|url|torchvision, source_ref?}
GET    /datasets/{id} | GET /datasets/{id}/versions
POST   /datasets/{id}/upload-sessions
GET    /upload-sessions/{id}/resume | POST /upload-sessions/{id}/complete
GET    /dataset-versions/{id} | .../analysis | .../viz/{chart_key}
POST   /dataset-versions/{id}/splits
```

### 2.3 Models
```
GET    /model-templates
GET    /projects/{id}/models | POST
GET    /models/{id} | GET /models/{id}/versions
PUT    /models/{id}/code | PUT /models/{id}/ir
POST   /models/{id}/code/edit | POST /models/{id}/generate-project
GET    /model-versions/{id} | .../files | .../cost
GET    /layer-explainers/{layer_type}
```

### 2.4 Runs, experiments, HPO
```
GET    /projects/{id}/runs | POST
GET    /runs/{id} | .../metrics?after_step= | .../logs?after_seq=&limit= | .../diagnosis
POST   /runs/{id}/stop | pause | resume | reproduce | apply-fix
POST   /projects/{id}/runs/compare | POST /projects/{id}/nl-search
GET    /projects/{id}/hpo-studies | POST
GET    /hpo-studies/{id} | .../trials
POST   /hpo-studies/{id}/promote
```

### 2.5 Explainability
```
POST   /registry-versions/{id}/explain | GET /registry-versions/{id}/explanations
POST   /registry-versions/{id}/predict-sample
```

### 2.6 Registry, deployments, monitoring
```
GET    /projects/{id}/registry | POST
GET    /registry/{id}/versions | POST | GET /registry-versions/{id} | .../download
POST   /registry-versions/{id}/stage | request-promotion | reject-promotion
GET    /projects/{id}/deployments | POST | GET /deployments/{id}
GET    /deployments/{id}/builds | .../builds/{build_id}/torchscript|onnx|mar | .../bundle
POST   /deployments/{id}/redeploy | rollback | stop
PATCH  /deployments/{id}/rate-limit | .../sampling-rate
GET    /deployments/{id}/keys | POST | POST .../keys/{key_id}/revoke
GET    /deployments/{id}/metrics | .../feature-statistics | .../drift-reports
POST   /deployments/{id}/drift-check | .../serving-alert-check
GET    /projects/{id}/alerts | POST /alerts/{id}/ack
```

Deployed endpoints:
```
GET    /api/v1/endpoints/{slug}/health | metadata | openapi.json
POST   /api/v1/endpoints/{slug}/predict      auth: X-Endpoint-Key
```

### 2.7 AI conversations and plans
```
GET    /projects/{id}/conversations | POST
GET    /conversations/{id}/messages | POST {content}   (returns when the turn ends; text streams over WS)
GET    /conversations/{id}/plans
GET    /plans/{id} | POST /plans/{id}/approve | reject
PATCH  /plans/{id}/steps/{step_id}
```

### 2.8 Documents, jobs, health
```
POST   /projects/{id}/documents/generate
GET    /projects/{id}/documents | .../documents/{kind}/history | GET /documents/{id}
POST   /documents/{id}/pin
GET    /jobs/{id} | POST /jobs/{id}/cancel
GET    /health | /health/ready
```

## 3. WebSocket Protocol

```
GET /api/v1/ws/ticket                   → {ticket}          (authenticated, one use, 60 s)
WSS /api/v1/ws?ticket=...               one multiplexed socket per client
```

Client → server frames:
```json
{ "op": "subscribe",   "channels": ["project:UUID", "conv:UUID"] }
{ "op": "unsubscribe", "channels": [...] }
{ "op": "ping" }
```

Server → client events use the envelope `{ "channel": "...", "event": "...", "data": {...}, "ts": "..." }`.

| Channel        | Events |
|----------------|--------|
| `project:{id}` | domain events such as `dataset.version_status`, `model.version_created`, `run.created`, `run.status`, `run.metrics`, `run.progress`, `run.log`, `job.progress`, `job.status_changed`, `hpo.trial_completed`, `deployment.status_changed`, `deployment.drift`, `comment.created` |
| `conv:{id}`    | `message.start`, `message.delta`, `message.tool_use`, `message.done`, `plan.created`, `plan.step_update` |

Events are best-effort; REST is the source of truth.

## 4. Error Codes (main ones)

| Code                                                                        | HTTP | Meaning |
|-----------------------------------------------------------------------------|------|---------|
| `auth.missing_token`, `auth.invalid_token`, `auth.token_expired`             | 401  | |
| `auth.invalid_credentials`                                                  | 401  | |
| `rbac.forbidden`                                                            | 403  | role too low, or an API key on a sign-in-only action |
| `resource.not_found`                                                        | 404  | |
| `resource.conflict`, `plan.not_approved`, `run.not_pausable`, `run.not_resumable` | 409 | |
| `validation.failed`                                                         | 422  | |
| `rate.limited`, `quota.ai_tokens_exceeded`, `quota.storage_exceeded`, `quota.training_exceeded` | 429 | |
| `ai.not_configured`, `ai.overloaded`, `jobs.unavailable`                    | 503  | |
