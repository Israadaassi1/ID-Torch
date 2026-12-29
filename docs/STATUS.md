# Status

State of the code on 2026-12-28. Paths are relative to the repository root. `api/` means `apps/api/src/studio_api/`.

The requirement-by-requirement history is in [11-remaining-roadmap.md](11-remaining-roadmap.md). Where it and this page disagree, check the code.

## Done

| Area | What works | Where |
|---|---|---|
| Accounts and projects | Email and password, GitHub sign-in, roles, invitations (emailed when SMTP is set), per-project API keys, quotas, audit log | `api/auth/`, `api/projects/`, `api/quotas.py`, `api/audit/` |
| Datasets | Upload, URL and torchvision sources; CSV, JSONL, zip, image, audio and video ingest; profiling, splits, leakage check, AI report | `api/datasets/` |
| Models | Templates, code and layer-list editing, AI code edit and project generation | `api/mlmodels/`, `packages/ir/` |
| Training | Tabular, image, text and audio trainers; pause, resume, stop, logs, metrics, failure diagnosis | `api/training/` |
| Experiments | Compare, natural-language search, reproduce, apply a suggested fix | `api/experiments/`, `api/runs/router.py` |
| Hyperparameter search | Optuna sweeps on your own model with the real trainer, or on a built-in test network; search space, live trials, cancel and promote, from the API and the Tune page | `api/hpo/`, `apps/web/src/app/(app)/p/[projectId]/tune/` |
| Explainability | Explanation jobs and a prediction inspector | `api/explain/` |
| Registry and deploy | Stages and promotion requests, TorchScript/ONNX export, self-host zip, TorchServe archive, endpoint keys, per-endpoint rate limit, rollback | `api/registry/`, `api/deploy/` |
| Monitoring | Prediction log, drift checks, latency and error alerts | `api/monitor/` |
| Docs, collaboration, learning mode | Generated documents, comments, presence, layer explainers | `api/docs/`, `api/collab/`, `api/realtime/`, `api/learning/` |
| AI assistant | Tool loop with plan and approval, history compaction. Tested with stand-in model responses only; see [Not verified](#not-verified) | `api/agent/` |

Audio and video note: audio can be ingested and used for training. Video can only be ingested.

## Known gaps

### Sandbox

| Gap | Where |
|---|---|
| The default `subprocess` mode has no isolation: no network block, no CPU or memory caps. The dev compose stack uses it. In that setup training code can read the containers' secrets, reach Postgres, Redis, storage and the internet, and write to the application's source (measured on 2026-12-28). | `api/sandbox_runner.py`, `api/settings.py` (`sandbox_mode`) |
| `container` mode needs the API and workers to run directly on the Docker host. When they are containers themselves, use `broker` mode, as `compose.prod.yaml` does. | `api/sandbox_runner.py` (docstring) |
| The sandbox broker holds the Docker socket, so whoever takes it over is root on the host. It has no network, secrets or port, and accepts only a workspace name, a Python command and variables. | `api/sandbox_broker.py` |
| All sandboxes share 16 slots, deployed models included (up to 4 per API process, 8 with the production stack's 2). Waiting for a slot counts against the caller's own time limit: at capacity a prediction or agent snippet can report a timeout though its code never started, and a run shows as running while it waits. | `api/sandbox_broker.py`, `api/deploy/inference.py` |
| `container` and `broker` mode are CPU only: no GPU flags are passed. There is no disk quota for a workspace. gVisor, a native Linux host and Linux bind-mount ownership have not been exercised. | `api/sandbox_runner.py`, `api/sandbox_broker.py` |
| Training runs and tuning trials have no wall-clock limit. | `api/training/executor.py`, `api/hpo/model_trial.py` |
| A handler that hangs inside a live worker is not reaped: the heartbeat thread keeps the job fresh. | `api/jobs/runtime.py` (`_heartbeating`) |
| In `container` mode a hard-killed worker can leave its container running: only the worker removes it. In `broker` mode the broker does. | `api/sandbox_runner.py` (`remove_container`) |
| The output of generated-code checks, agent snippets, explanations and sample predictions is held in memory without a limit while the process runs. | `api/sandbox_runner.py` (`run`) |

### Security and access

| Gap | Where |
|---|---|
| An open WebSocket stays connected and subscribed after its API key is revoked. | `api/realtime/router.py` |
| Comment targets of type `code_file` are not checked against the project. | `api/collab/router.py` (`_check_references`) |
| An API key of a project admin can change project settings, including `auto_approve_agent`. | `api/auth/deps.py` (`_SIGNED_IN_ONLY`) |
| A stolen refresh token used within the grace window (10 s after rotation) is accepted and not flagged at once. | `api/auth/service.py` (`_within_grace`) |
| The grace window is measured with the API host's clock. | `api/auth/service.py` (`_now`) |

### Tuning

| Gap | Where |
|---|---|
| Trial time does not count towards the training-minutes quota; only runs do. The quota is checked when a study on your own model is created and when a study is promoted. A study on the built-in network is not checked at creation. | `api/quotas.py` (`check_training_quota`), `api/hpo/runner.py` |
| Trials run one after another. A trial on your own model starts a new process that imports PyTorch again, which adds seconds to each trial. | `api/hpo/runner.py` (`_optimize`), `api/hpo/model_trial.py` |
| Tuning a text or audio model has no test. | `apps/api/tests/test_hpo_model.py` |
| There is no cancelled status. A cancelled sweep is stored as completed (it has a best trial) or failed, with a summary starting "Sweep cancelled". | `api/hpo/runner.py` (`CANCELLED_PREFIX`) |

### Training output

| Gap | Where |
|---|---|
| Ordinary newline-terminated output is stored without a total limit. | `api/training/executor.py` (`_store_logs`) |
| In container mode, stopping a run while log inserts are stuck in the database removes the container only once they finish. | `api/sandbox_runner.py` (`stop`) |
| While Redis is down, a run that prints heavily slows to roughly 100 log lines per second. No line is lost. | `api/training/executor.py` (`_append_log`) |
| A learning rate so high that only the validation loss becomes infinite is diagnosed as a data problem. The advice mentions divergence last. | `api/training/debugger.py` |
| A progress bar that only uses `\r` shows nothing in the live log until a newline or the end of the output. | `api/training/executor.py` (`_log_lines`) |
| A process that training code leaves behind no longer holds up the run, but in `subprocess` mode nothing kills it. | `api/training/executor.py` (`_run_and_stream`) |
| Runs paused before the fix may have several `Artifact` rows for one checkpoint. They remain, and each counts towards the storage quota. | `api/training/executor.py` (`_collect_outputs`), `api/quotas.py` |

### Datasets

| Gap | Where |
|---|---|
| Uploads made concurrently before the fix may already be mixed. Suspects: versions of one dataset that share `storage_prefix` but differ in size or row count. Splits share it with equal values. Nothing detects or repairs this. | `api/datasets/service.py` (`chart_object_key`) |
| A split made before the AI report finishes never gets the report. | `api/datasets/service.py` (`create_splits`), `api/datasets/report.py` |
| Dataset ingest, torchvision fetch and explanation jobs ignore cancellation while running. | `api/datasets/ingest.py`, `api/datasets/fetch.py`, `api/explain/worker.py` |

### Jobs, serving, tests

| Gap | Where |
|---|---|
| A row is committed before its job exists, so a crash in between can strand it. | `api/datasets/service.py` (`complete_upload`), `api/hpo/runner.py` (`launch_study`) |
| Stopping a run commits "stopped" before it cancels the job. If the API dies in between, the trainer runs on and a second stop is refused with 409. | `api/runs/router.py` (`stop_run`) |
| If the process dies while a plan runs, the plan stays "executing". The conversation still works. | `api/agent/orchestrator.py` (`approve_plan`) |
| Compaction can cut between a tool call and its result. The assistant then does not see that result; the plan record keeps it. | `api/agent/compaction.py` (`select_cutoff_index`), `api/agent/history.py` |
| There is no retry route for a failed sweep. | `api/hpo/router.py` |
| A job redelivered right after a worker crash is dropped, because its heartbeat still looks fresh. The reaper fails it later: after 30 minutes without a heartbeat, checked every 10 minutes. | `api/jobs/runtime.py` (`is_stale_running`), `api/jobs/service.py` (`reap_stale_jobs`) |
| Database restore has only been rehearsed on a small development database. | [10-devops-deployment.md](10-devops-deployment.md) section 7 |
| The first prediction of an endpoint starts a sandbox and loads PyTorch: about 3 seconds on the production stack on a development machine, more on a busy one. The same happens after 10 idle minutes, after a crash, and when an API process serves more than 4 builds in turn. Requests for one model run one after another in each API process. With more busy builds than places, the builds take turns, and each turn costs a start. The 50 s limit covers the wait and the prediction, not the rest of the request: under a deliberate overload the slowest answer took 58 s, close to the 60 s after which nginx gives up. | `api/deploy/inference.py` |
| The TorchServe handler differs from the hosted endpoint in two cases: it refuses numbers written as strings, and accepts 3-D input. | `api/deploy/bundle.py` (`HANDLER_PY`) |
| Deployed endpoints take tensors for every input type. A deployed audio model expects log-mel features. | `api/deploy/router.py` (`PredictRequest`) |
| Tests write into the same MinIO buckets as development data. | `apps/api/tests/conftest.py` |
| Telemetry is per epoch, not per step. | `api/training/train_script.py` |

### Not built

These were deferred in [11-remaining-roadmap.md](11-remaining-roadmap.md) section 6, or are still missing from it.

- Multi-GPU (DDP) training.
- TensorRT export.
- A permanent container per endpoint with its own scaling and metrics. In production each served model does get its own sandbox container, started on demand.
- Training on video.
- A drag-and-drop model canvas. `Add` and `Concat` exist in `packages/ir` but the web builder does not offer them.
- Google sign-in. Only GitHub is implemented (`api/auth/oauth.py`).
- Hugging Face dataset ids as a source (`api/datasets/fetch.py`).

### Deployment tier

The production tier is **single-host only**. The Ansible roles, nginx config and `.github/workflows/deploy.yaml` have never run against a real host. Checked locally: `compose.prod.yaml` with the `studio-api:dev` image and the current source mounted (no `web`); the rendered nginx config with `nginx -t` on 1.24 and 1.30, and presigned upload and download through it to MinIO on 1.24 with self-signed certificates; `ansible-playbook --syntax-check`, `ansible-lint` and the single-host assertion. No role has been applied to a host.

| Gap | Where |
|---|---|
| A release from before the sandbox broker does not run under the current `compose.prod.yaml`. `deploy.yaml` refuses such a rollback; it needs that release's own compose file. | `.github/workflows/deploy.yaml` |
| A job still running 2 minutes after a deploy starts is killed and not resumed. It shows as running until the reaper fails it. | `compose.prod.yaml` (`stop_grace_period`), `api/jobs/abandoned.py` |
| Separate worker hosts, several app hosts and GPU workers are not supported. | `infra/ansible/site.yml` |
| Containers on the compose network can call the API directly and fake their address, which weakens the per-IP rate limits. | `compose.prod.yaml` (`--forwarded-allow-ips`) |
| A deploy recreates the containers, so there is a short outage. | `.github/workflows/deploy.yaml` |
| Database backups are stored in MinIO on the same host. Nothing copies them elsewhere, and nothing expires old object versions. | `compose.prod.yaml` |
| Re-running Ansible rewrites `.env`, including the deployed image tag. | `infra/ansible/roles/app/templates/env.j2` |
| TLS certificates for the app and storage host names are set up by hand. | `infra/ansible/roles/nginx` |
| The storage host name must be served on port 443: nginx forwards `Host` without a port, and the URL signature covers it. | `infra/ansible/roles/nginx` |
| `apt_repository` is deprecated and goes away in ansible-core 2.25. | `infra/ansible/roles/docker` |

### Not verified

- **The AI features have not been run against the real Anthropic API.** The assistant, AI dataset reports, failure diagnosis by the model, code editing and project generation are tested only with stand-in responses; no API key was available. The model ids in `api/agent/llm_client.py` (`DEFAULT_MODEL`, `CHEAP_MODEL`) are on Anthropic's model list as of December 2026, but no request has been sent with them. Verify by setting `STUDIO_ANTHROPIC_API_KEY`, sending the assistant a message that needs a plan, approving it, and requesting a dataset report.
- The CI step "Container sandbox tests (real Docker)" has not run on GitHub: no remote branch contains it. Verify by pushing the branch and reading the workflow run.
- The TorchServe archive has not been run in a real TorchServe. Its handler is tested with a stand-in context (`apps/api/tests/test_mar.py`). Verify by serving a built `.mar` and sending good and bad input.
- `docker compose -f infra/compose.dev.yaml watch web` has not been checked on Linux. Verify by editing a file under `apps/web/src` while it runs.
- Performance targets have not been measured. Verify with the k6 scripts in [load/](../load/README.md) against a deployed API.
