# Status

State of the code on 2026-12-31. Paths are relative to the repository root. `api/` means `apps/api/src/studio_api/`.

The requirement-by-requirement history is in [11-remaining-roadmap.md](11-remaining-roadmap.md). Where it and this page disagree, check the code.

## Done

| Area | What works | Where |
|---|---|---|
| Accounts and projects | Email and password, GitHub and Google sign-in, roles, invitations (emailed when SMTP is set), per-project API keys, quotas, audit log | `api/auth/`, `api/projects/`, `api/quotas.py`, `api/audit/` |
| Datasets | Upload, URL, Hugging Face and torchvision sources; CSV, JSONL, zip, image, audio and video ingest; image masks and COCO boxes; profiling, charts with PNG export, splits, leakage check, AI report with its charts | `api/datasets/` |
| Models | Templates, two of them on pretrained ImageNet networks; code editor; layer list and drag-and-drop canvas, with branches; AI code edit and project generation | `api/mlmodels/`, `packages/ir/` |
| Training | Tabular, image, text, audio, segmentation, detection and text-to-text trainers; pause, resume, stop, optional time limit, logs, metrics, live progress within an epoch, failure diagnosis | `api/training/` |
| Experiments | Compare, natural-language search, reproduce, apply a suggested fix | `api/experiments/`, `api/runs/router.py` |
| Hyperparameter search | Optuna sweeps on your own model with the real trainer, or on a built-in test network; search space, time and memory limits per trial, live trials, cancel, retry and promote, from the API and the Tune page | `api/hpo/`, `apps/web/src/app/(app)/p/[projectId]/tune/` |
| Explainability | Explanation jobs and a prediction inspector | `api/explain/` |
| Registry and deploy | Stages and promotion requests, TorchScript/ONNX export, self-host zip, TorchServe archive, endpoint keys, per-endpoint rate limit, rollback | `api/registry/`, `api/deploy/` |
| Monitoring | Prediction log, drift checks, alerts on latency, errors, missing and out-of-range values, with an AI explanation when a key is set | `api/monitor/` |
| Docs, collaboration, learning mode | Generated documents, marked when out of date; comments, presence, layer explainers | `api/docs/`, `api/collab/`, `api/realtime/`, `api/learning/` |
| AI assistant | Tool loop with plan and approval, history compaction, recovery of interrupted plans. Tested with stand-in model responses only; see [Not verified](#not-verified) | `api/agent/` |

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
| Training runs have no wall-clock limit unless `STUDIO_TRAINING_MAX_SECONDS` is set. It does not cover sweeps: a trial has a limit only if its study sets one. | `api/training/executor.py`, `api/hpo/budget.py` |
| A handler that hangs inside a live worker is not reaped: the heartbeat thread keeps the job fresh. | `api/jobs/runtime.py` (`_heartbeating`) |
| In `container` mode a hard-killed worker can leave its container running: only the worker removes it. In `broker` mode the broker does. | `api/sandbox_runner.py` (`remove_container`) |

### Security and access

| Gap | Where |
|---|---|
| An open WebSocket keeps its access for up to a minute after its API key is revoked, its user removed from the project, or the project deleted. | `api/realtime/router.py` (`_watch_access`) |
| An API key of a project admin can change the project's quotas. | `api/projects/router.py` (`update_project_settings`) |
| A stolen refresh token used within the grace window (10 s after rotation) is accepted and not flagged at once. | `api/auth/service.py` (`_within_grace`) |
| Registering does not check that the email belongs to you, so someone can use your address until you sign in with GitHub or Google. That first sign-in removes their password, sessions and API keys. Projects they made, those projects' members and their endpoint keys stay. Accounts linked before this was added (2027-01-01) keep their password. | `api/auth/service.py` (`drop_unverified_access`) |
| There is no way to set or reset a password. An account whose password was removed signs in with GitHub or Google only. | `api/auth/` |
| The `state` of a GitHub or Google sign-in is signed but not tied to the browser that started it, and the PKCE verifier can be read from it. Someone could make you finish a sign-in to their account. | `api/auth/tokens.py` (`mint_oauth_state`) |
| The grace window is measured with the API host's clock. | `api/auth/service.py` (`_now`) |

### Tuning

| Gap | Where |
|---|---|
| In `broker` mode (production) a study's memory limit relies on the figure the trainer reports, which hostile model code can understate. The sandbox's own memory limit still applies. In `subprocess` mode memory is sampled twice a second, so a short spike can be missed. | `api/hpo/budget.py`, `api/sandbox_broker.py` |
| A sweep that uses up the training-minutes quota is not stopped midway, as with runs. | `api/quotas.py` (`check_training_quota`) |
| Trials run one after another. A trial on your own model starts a new process that imports PyTorch again, which adds seconds to each trial. | `api/hpo/runner.py` (`_optimize`), `api/hpo/model_trial.py` |
| There is no cancelled status. A cancelled sweep is stored as completed (it has a best trial) or failed, with a summary starting "Sweep cancelled". | `api/hpo/runner.py` (`CANCELLED_PREFIX`) |

### Training output

| Gap | Where |
|---|---|
| In container mode, stopping a run while log inserts are stuck in the database removes the container only once they finish. | `api/sandbox_runner.py` (`stop`) |
| While Redis is down, a run that prints heavily slows to roughly 100 log lines per second. No line is lost. | `api/training/executor.py` (`_append_log`) |
| A progress bar that only uses `\r` shows nothing in the live log until a newline or the end of the output. | `api/training/executor.py` (`_log_lines`) |
| A process that training code leaves behind no longer holds up the run, but in `subprocess` mode nothing kills it. | `api/training/executor.py` (`_run_and_stream`) |
| Runs paused before the fix may have several `Artifact` rows for one checkpoint. They remain, and each counts towards the storage quota. | `api/training/executor.py` (`_collect_outputs`), `api/quotas.py` |

### Datasets

| Gap | Where |
|---|---|
| Uploads made concurrently before the fix may already be mixed. Suspects: versions of one dataset that share `storage_prefix` but differ in size or row count. Splits share it with equal values. Nothing detects or repairs this. | `api/datasets/service.py` (`chart_object_key`) |
| Splits that missed their AI report, and image galleries of datasets ingested before 2026-12-30, are not filled in afterwards. | `api/datasets/report.py`, `api/datasets/profilers.py` |
| Segmentation and detection datasets have no class-balanced splits. | `api/datasets/layouts.py` |
| A Hugging Face import takes one subset and one split, and only from the Parquet copy Hugging Face makes. Datasets without one, and those it converts only in part (the largest), are refused. So are splits of more than 100,000 images or clips. Rows without a class are left out of image, audio and text datasets without saying so. Boxes and masks are not imported as labels. | `api/datasets/huggingface.py` |
| Cancelling a dataset or explanation job waits for the current step when that is torchvision's own download, the profiling of one file, or an explanation's downloads. | `api/datasets/ingest.py`, `api/datasets/fetch.py`, `api/explain/worker.py` |

### Jobs, serving, tests

| Gap | Where |
|---|---|
| A row is committed before its job exists, so a crash in between can strand it. | `api/datasets/service.py` (`complete_upload`), `api/hpo/runner.py` (`launch_study`) |
| A plan whose process died is closed after 5 minutes of silence. Beat does this; without Beat it happens when someone opens the conversation. During a rolling deploy, a plan that a process of the old release has run for more than 5 minutes is closed too. | `api/agent/orchestrator.py` (`recover_stale_plans`), `api/agent/scheduler.py` |
| A job redelivered right after a worker crash is dropped, because its heartbeat still looks fresh. The reaper fails it later: after 30 minutes without a heartbeat, checked every 10 minutes. | `api/jobs/runtime.py` (`is_stale_running`), `api/jobs/service.py` (`reap_stale_jobs`) |
| Database restore has only been rehearsed on a small development database. | [10-devops-deployment.md](10-devops-deployment.md) section 7 |
| The first prediction of an endpoint starts a sandbox and loads PyTorch: about 3 seconds on the production stack on a development machine, more on a busy one. The same happens after 10 idle minutes, after a crash, and when an API process serves more than 4 builds in turn. Requests for one model run one after another in each API process. With more busy builds than places, the builds take turns, and each turn costs a start. The 50 s limit covers the wait and the prediction, not the rest of the request: under a deliberate overload the slowest answer took 58 s, close to the 60 s after which nginx gives up. | `api/deploy/inference.py` |
| The TorchServe handler differs from the hosted endpoint in two cases: it refuses numbers written as strings, and accepts 3-D input. | `api/deploy/bundle.py` (`HANDLER_PY`) |
| Deployed endpoints take tensors for every input type. A deployed audio model expects log-mel features. | `api/deploy/router.py` (`PredictRequest`) |
| Tests write into the same MinIO buckets as development data. | `apps/api/tests/conftest.py` |
| Progress within an epoch is sent about once a second and never stored: a page opened mid-epoch shows it from the next event. GPU use needs `pynvml` in the image and has not been tried on a GPU. | `api/training/train_script.py` |
| The prediction log stores whole inputs. For an image endpoint each row is large; lower the endpoint's sampling rate. | `api/monitor/service.py` (`log_prediction`) |
| The missing-value and out-of-range checks need a tabular training CSV. JSON `null` is refused by the endpoint and not logged, so it is not counted. A small training set gives a narrow range, so out-of-range alerts can be noisy. | `api/monitor/drift.py`, `api/monitor/serving_alerts.py` |

### Models and builder

| Gap | Where |
|---|---|
| A `PretrainedBackbone` layer takes colour images of at least 64 x 64. Unfrozen, it trains at the same learning rate as the other layers, so a low one is needed. Its full weights are stored with every checkpoint, frozen or not. A generated project (`train.py`) does not load the ImageNet weights: only the platform's own trainer does. | `packages/ir/src/studio_ir/backbones.py`, `api/training/pretrained.py` |
| The first training with a pretrained network needs a worker that can reach `download.pytorch.org` and the address it redirects to (`download-r2.pytorch.org` on 2027-01-01). | `api/training/pretrained.py` |
| The segmentation and detection templates train from scratch: no pretrained weights. The detector learns one box per grid cell. Explanations are refused. The prediction inspector shows the mask or the boxes on an image resized to the model's input; boxes under 25% confidence are left out. | `api/training/trainers.py`, `api/mlmodels/templates.py` |
| Text-to-text models use whole words, no subwords, and greedy answers, no beam search. They need a CSV, not JSONL. Explanations and project generation are refused, and deployed endpoints take and return tensors. The template at its default length of 32 reached 86% exact match on a test task with 3 to 12 words; longer texts were not tried. | `api/training/trainers.py`, `api/training/seq2seq_text.py` |
| Attention layers do not know word order. A hand-built text-to-text model needs a layer that mixes positions on its source side, as the template's `src_pos` does. | `api/mlmodels/templates.py` (`seq2seq_transformer`) |
| The self-host zip and the TorchServe archive answer 500, not 422, to a token id beyond the smaller of two vocabularies. The template gives both the same size. | `api/deploy/bundle.py` |
| A model with `Add` or `Concat`, or a branched one with LSTM, GRU or attention, becomes custom code when its code is edited as text: the parser reads only chains, and graphs with a `Slice` or decoder layer. | `packages/ir/src/studio_ir/parse.py` |
| The builder checks shapes, not data types. Layer positions on the canvas are not saved. | `apps/web/src/lib/ir-graph.ts` |
| The browser's Back button can drop unsaved model edits without asking. Links, reloads, the command palette and switching tab or model ask first. | `apps/web/src/lib/unsaved.ts` |

### Not built

These were deferred in [11-remaining-roadmap.md](11-remaining-roadmap.md) section 6, or are still missing from it.

- Multi-GPU (DDP) training.
- TensorRT export.
- A permanent container per endpoint with its own scaling and metrics. In production each served model does get its own sandbox container, started on demand.
- Training on video.
- Pretrained weights other than ImageNet ResNet-18 and ResNet-50, and for anything but images.
- Private and gated Hugging Face datasets, and importing models from Hugging Face.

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

- On 2026-12-31 all of CI passed on GitHub for the first time, on `main` at `839213a`: the API tests, the container sandbox tests, the web job and the browser test. The images were built and published. Before that, the API tests passed on Linux (Ubuntu under WSL, CPU PyTorch), and training, deployment and explanations ran in real Docker containers, both directly and through the sandbox broker with the settings of `compose.prod.yaml`. The whole `compose.prod.yaml` stack, with freshly built images behind the project's nginx config and a self-signed certificate, took a segmentation and a seq2seq model from upload to prediction in a browser. Not exercised: a real server, a GPU, and the canvas on a real touch device.
- **The AI features have not been run against the real Anthropic API.** The assistant, AI dataset reports, failure diagnosis by the model, code editing and project generation are tested only with stand-in responses; no API key was available. The model ids in `api/agent/llm_client.py` (`DEFAULT_MODEL`, `CHEAP_MODEL`) are on Anthropic's model list as of December 2026, but no request has been sent with them. Verify by setting `STUDIO_ANTHROPIC_API_KEY`, sending the assistant a message that needs a plan, approving it, and requesting a dataset report.
- **Google sign-in has not been run against Google.** It is tested with stand-in responses; no client id was available. Verify by creating an OAuth client in the Google Cloud console with the redirect address `<STUDIO_API_BASE_URL>/api/v1/auth/oauth/google/callback`, setting `STUDIO_GOOGLE_CLIENT_ID` and `STUDIO_GOOGLE_CLIENT_SECRET`, and signing in.
- The TorchServe archive has not been run in a real TorchServe. Its handler is tested with a stand-in context (`apps/api/tests/test_mar.py`). Verify by serving a built `.mar` and sending good and bad input.
- `docker compose -f infra/compose.dev.yaml watch web` has not been checked on Linux. Verify by editing a file under `apps/web/src` while it runs.
- Performance targets have not been measured. Verify with the k6 scripts in [load/](../load/README.md) against a deployed API.
