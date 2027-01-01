# ID-Torch — Data Model

> **Design document, written 2026-07-12.** It describes the target, not what is built. For what is built today see [ARCHITECTURE.md](../ARCHITECTURE.md) and [STATUS.md](STATUS.md). The schema of record is `apps/api/src/studio_api/models/` and `apps/api/migrations/`.
>
> **Main differences today:** no `notifications` table; no partitioning or trigram indexes; `api_keys` has no `scopes` and always has a project; `runs` has no `hpo_trial_id`; `hpo_studies` has `dataset_version_id` and an optional `model_version_id` instead of `ml_model_id`; `conversations` store `compacted_summary` and `compacted_through_id`; `deployments` has no `runtime` column and `target` is `managed_cpu` or `download_bundle`; `refresh_tokens` also has `family_id`; extra tables `prediction_logs`, `explanations` and `layer_explainers`.
>
> **Object storage today:** datasets `datasets/{project}/{dataset}/{random id}/{file}` for uploads and `.../v{n}/{file}` for URL, Hugging Face and torchvision fetches; code `code/{project}/{sha256}.json`; checkpoints `runs/{run}/checkpoints/{name}`; charts `viz/{version}/{chart}.json`; exports `exports/{deployment}/{build}/model.ts|.onnx`; bundles `bundles/{deployment}/{build}/self-host.zip|model.mar`; backups `backups/db/`. Prediction logs are in Postgres. Of the retention table, only the 30-day project purge and backup pruning were found in the code.

| Field       | Value                                                                                                                                                                                 |
|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Document    | Data Model (PostgreSQL 16 + object storage layout)                                                                                                                                    |
| Version     | 1.0                                                                                                                                                                                   |
| Date        | 2026-07-12                                                                                                                                                                            |
| Conventions | All tables: `id UUID PK (uuidv7)`, `created_at`, `updated_at` timestamptz. Soft delete via `deleted_at` where noted. FKs `ON DELETE CASCADE` within a project aggregate unless noted. |
| Related     | [02-architecture.md](02-architecture.md), [05-api-spec.md](05-api-spec.md)                                                                                                            |

---

## 1. Entity-Relationship Overview

```
users ─┬─< project_members >─┬─ projects
       │                     ├─< datasets ─< dataset_versions ─< dataset_analyses
       │                     ├─< ml_models ─< model_versions (IR + code refs)
       │                     ├─< runs ─< run_metrics / run_logs / artifacts
       │                     │        └─< hpo_studies ─< hpo_trials
       │                     ├─< registry_models ─< registry_versions
       │                     ├─< deployments ─< deployment_builds / endpoint_keys
       │                     │        └─< endpoint_metrics / drift_reports / alerts
       │                     ├─< conversations ─< messages ─< plans ─< plan_steps
       │                     ├─< documents (generated docs)
       │                     ├─< comments / activity_events
       │                     └─< jobs (all async work)
       └─< api_keys, ai_usage, notifications
```

## 2. Tables

### 2.1 Identity & Access

```sql
users (
  id, email CITEXT UNIQUE NOT NULL, password_hash TEXT NULL,  -- null for OAuth-only
  name TEXT, avatar_url TEXT,
  session_epoch INT DEFAULT 0,      -- raised to end all sessions
  learning_mode_default BOOL DEFAULT false,
  deleted_at
)

oauth_identities ( provider, subject, user_id FK, PK (provider, subject) )  -- GitHub and Google accounts

refresh_tokens ( id, user_id FK, token_hash TEXT UNIQUE, expires_at, revoked_at, user_agent, ip )

api_keys ( id, user_id FK, project_id FK NULL, name, key_hash UNIQUE, scopes TEXT[], last_used_at, revoked_at )

projects (
  id, owner_id FK users, name, slug UNIQUE per owner, description,
  settings JSONB DEFAULT '{}',      -- auto_approve_agent bool, require_prod_approval bool, quotas overrides
  archived_at, deleted_at
)

project_members ( project_id FK, user_id FK, role ENUM(owner,admin,editor,viewer), PRIMARY KEY(project_id,user_id) )

invitations ( id, project_id FK, email, role, token_hash, expires_at, accepted_at )
```

### 2.2 Datasets

```sql
datasets ( id, project_id FK, name, modality ENUM(image,tabular,text,audio,video,mixed),
           source ENUM(upload,url,huggingface,torchvision), source_ref TEXT, deleted_at )

dataset_versions (
  id, dataset_id FK, version INT,                 -- (dataset_id, version) UNIQUE, immutable
  storage_prefix TEXT NOT NULL,                   -- s3://datasets/{project}/{dataset}/{version}/
  size_bytes BIGINT, num_samples BIGINT,
  schema JSONB,                                   -- inferred columns/classes/shapes
  splits JSONB,                                   -- {train: {seed, fraction|manifest_key}, val:…, test:…}
  status ENUM(uploading,processing,ready,failed)
)

dataset_analyses (
  id, dataset_version_id FK, job_id FK,
  summary JSONB,           -- stats: missing, imbalance, duplicates, corrupt, distributions
  findings JSONB,          -- typed findings [{kind, severity, message, evidence}]
  report_md TEXT,          -- AI-written narrative report (FR-3.5)
  viz_manifest JSONB       -- keys of precomputed chart payloads in object storage
)

upload_sessions ( id, dataset_id FK, user_id FK, total_bytes, received_bytes, part_count, status, expires_at )
```

### 2.3 Models (authoring)

```sql
ml_models ( id, project_id FK, name, task ENUM(image_classification, object_detection, segmentation,
            text_classification, seq2seq, tabular_classification, tabular_regression, audio_classification, custom),
            deleted_at )

model_versions (
  id, ml_model_id FK, version INT,               -- append-only
  ir JSONB NULL,                                  -- canonical typed graph (null if pure custom code)
  code_snapshot_key TEXT NOT NULL,                -- object storage key of code tarball (content-addressed)
  entrypoint TEXT DEFAULT 'model.py:Model',
  shape_report JSONB,                             -- per-layer shapes/params/FLOPs (FR-5.5)
  created_by ENUM(user,agent), parent_version INT NULL
)
```

### 2.4 Runs & Experiments

```sql
runs (
  id, project_id FK, ml_model_id FK, model_version_id FK,
  dataset_version_id FK, name, seed INT,
  config JSONB NOT NULL,                          -- full training config (optimizer, lr, epochs, aug…)
  environment JSONB,                              -- package versions, cuda, gpu name
  status ENUM(queued,starting,running,paused,succeeded,failed,stopped),
  best_metric JSONB,                              -- {name, value, step}
  started_at, finished_at, failure JSONB NULL,    -- {exc_type, message, traceback_key, diagnosis_id}
  hpo_trial_id FK NULL
)

run_metrics (                                      -- PARTITION BY RANGE (created_at), monthly
  run_id FK, step BIGINT, split ENUM(train,val,test,sys),
  name TEXT, value DOUBLE PRECISION, created_at,
  PRIMARY KEY (run_id, split, name, step)
)   -- sys split carries gpu_util, gpu_mem, cpu, throughput, lr, grad_norm

run_logs ( run_id FK, seq BIGINT, stream ENUM(stdout,stderr), line TEXT, created_at,
           PRIMARY KEY (run_id, seq) )             -- retained 90 days, then archived to object storage

artifacts ( id, run_id FK NULL, project_id FK, kind ENUM(checkpoint,onnx,torchscript,plot,report,export_bundle,other),
            storage_key TEXT, size_bytes, metadata JSONB )

diagnoses ( id, run_id FK, root_cause TEXT, error_class TEXT,     -- FR-9 taxonomy
            explanation_md TEXT, fixes JSONB,                     -- [{title, plan_id?}]
            code_refs JSONB )                                     -- [{file, line_start, line_end}]

hpo_studies ( id, project_id FK, ml_model_id FK, objective JSONB,  -- {metric, direction, constraints}
              search_space JSONB, algorithm ENUM(tpe,random,grid), pruner ENUM(none,asha,median),
              max_trials INT, status, best_trial_id FK NULL, summary_md TEXT )

hpo_trials ( id, study_id FK, number INT, params JSONB, value DOUBLE PRECISION NULL,
             state ENUM(running,complete,pruned,failed), run_id FK NULL )
```

### 2.5 Registry & Deployment

```sql
registry_models ( id, project_id FK, name UNIQUE per project, description, deleted_at )

registry_versions (
  id, registry_model_id FK, version INT,          -- immutable (FR-12.4)
  run_id FK, model_version_id FK, dataset_version_id FK,
  checkpoint_key TEXT, signature JSONB,           -- input/output tensor spec
  metrics JSONB, size_bytes,
  stage ENUM(none,staging,production,archived) DEFAULT 'none',
  stage_changed_by FK users, stage_changed_at
)

deployments (
  id, project_id FK, registry_version_id FK,
  slug UNIQUE, target ENUM(managed_cpu,managed_gpu,download_bundle),
  runtime ENUM(fastapi_torch,fastapi_onnx,torchserve),
  config JSONB,                                   -- replicas, rate_limit, sampling_rate for pred logging
  status ENUM(building,deploying,healthy,degraded,stopped,failed),
  active_build_id FK NULL, previous_build_id FK NULL   -- blue/green + rollback (FR-13.5)
)

deployment_builds ( id, deployment_id FK, registry_version_id FK,
                    status ENUM(queued,building,testing,ready,failed),
                    -- export artifacts, one object-storage key each:
                    torchscript_key, onnx_key, bundle_key (self-host zip),
                    mar_key (TorchServe archive),
                    signature JSONB, smoke_report JSONB (parity, latency), error )

endpoint_keys ( id, deployment_id FK, name, key_hash UNIQUE, revoked_at )

endpoint_metrics (                                 -- coarse rollups; raw scrape lives in Prometheus
  deployment_id FK, window_start timestamptz, requests INT, errors INT,
  p50_ms REAL, p95_ms REAL, p99_ms REAL, PRIMARY KEY (deployment_id, window_start)
)

drift_reports ( id, deployment_id FK, job_id FK, window JSONB,
                input_drift JSONB, prediction_drift JSONB, data_quality JSONB,
                severity ENUM(ok,warning,critical), narrative_md TEXT )

alerts ( id, project_id FK, deployment_id FK NULL, run_id FK NULL,
         rule JSONB, severity, title, body_md TEXT, ai_recommendation_md TEXT,
         acknowledged_by FK NULL, acknowledged_at )
```

### 2.6 AI / Agent

```sql
conversations ( id, project_id FK, title, compaction_state JSONB NULL, archived_at )

messages (
  id, conversation_id FK, role ENUM(user,assistant,system),
  content JSONB NOT NULL,        -- Anthropic content-block array, verbatim (incl. tool_use/tool_result/compaction)
  usage JSONB NULL,              -- token accounting for assistant turns
  created_at
)

plans (
  id, conversation_id FK, message_id FK, title,
  status ENUM(draft,awaiting_approval,approved,executing,completed,failed,rejected,cancelled),
  auto_approved BOOL DEFAULT false
)

plan_steps (
  id, plan_id FK, ordinal INT, title, tool_name TEXT, tool_args JSONB,
  status ENUM(pending,approved,skipped,running,succeeded,failed),
  result_summary TEXT, result_refs JSONB,          -- entities created/modified (FR-2.6)
  error TEXT NULL
)

ai_usage ( id, user_id FK, project_id FK, model TEXT, input_tokens INT, output_tokens INT,
           cache_read_tokens INT, cache_write_tokens INT, purpose TEXT, created_at )
```

### 2.7 Collaboration, Docs, Jobs

```sql
comments ( id, project_id FK, author_id FK, target_type ENUM(run,registry_version,dataset,code_file,plan),
           target_id UUID, anchor JSONB NULL,      -- e.g. {file, line} for code comments
           body_md TEXT, resolved_at, parent_id FK NULL )

activity_events ( id, project_id FK, actor_type ENUM(user,agent,system), actor_id UUID NULL,
                  event TEXT,                      -- 'run.started', 'deployment.rolled_back', …
                  payload JSONB, created_at )      -- append-only; feeds UI activity feed

documents ( id, project_id FK, kind ENUM(readme,model_card,experiment_report,deploy_guide,api_reference),
            target_id UUID NULL, content_md TEXT, pinned_sections JSONB, generated_by_job FK, version INT )

notifications ( id, user_id FK, kind, title, body, link, read_at )

jobs (
  id, project_id FK NULL, kind ENUM(dataset_analysis,training,hpo_trial,xai,embedding_projection,
        codegen_test,image_build,export,drift_check,docgen),
  queue TEXT, celery_task_id TEXT, status ENUM(queued,running,succeeded,failed,cancelled),
  args JSONB, progress REAL, error TEXT, started_at, finished_at
)

audit_log ( id, actor_id, action, target, ip, user_agent, payload JSONB, created_at )  -- privileged actions (NFR-4)
```

## 3. Indexing Highlights

- `run_metrics`: PK covers the hot query (`run_id, split, name, step`); BRIN on `created_at` per partition.
- `messages (conversation_id, created_at)`; `activity_events (project_id, created_at DESC)`.
- `artifacts (project_id, kind)`; `jobs (status, queue)` partial index on non-terminal states.
- Trigram (`pg_trgm`) indexes on `projects.name`, `datasets.name`, `registry_models.name` for search.
- All FK columns indexed (enforced by migration lint).

## 4. Object Storage Layout (MinIO/S3)

```
datasets/{project_id}/{dataset_id}/{version}/...          raw data + split manifests
code/{project_id}/{sha256}.tar.gz                          content-addressed code snapshots
runs/{run_id}/checkpoints/{epoch|best|last}.pt
runs/{run_id}/artifacts/{artifact_id}/...
runs/{run_id}/traceback.txt
viz/{dataset_version_id}/{chart_key}.json                  precomputed chart payloads
exports/{registry_version_id}/{onnx|torchscript|trt}/...
bundles/{deployment_id}/self-host.zip
predlogs/{deployment_id}/{yyyy-mm-dd}/{hour}.parquet       sampled prediction logs for drift
docs/{document_id}/{version}.md|.pdf
```

Bucket policies: private by default; browser access only via presigned URLs minted by the API (uploads and downloads both).

## 5. Data Lifecycle & Retention

| Data                                       | Retention                                                       |
|--------------------------------------------|-----------------------------------------------------------------|
| Soft-deleted projects                      | Purged after 30 days                                            |
| `run_logs` in Postgres                     | 90 days → archived to object storage                            |
| Prediction logs                            | 180 days (configurable per deployment)                          |
| Refresh tokens                             | Deleted on expiry/revocation                                    |
| `ai_usage`, `audit_log`, `activity_events` | Append-only, retained indefinitely (v1.0)                       |
| Dataset/registry versions                  | Immutable; deletable only with project or explicit admin action |
