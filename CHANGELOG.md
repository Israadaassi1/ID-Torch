# Changelog

## Unreleased

- **Security:** a GitHub or Google sign-in can only be finished in the browser that started it. Before, a prepared link could sign you in to someone else's account. `NEXT_PUBLIC_API_URL` and `STUDIO_API_BASE_URL` must name the same host, or the sign-in fails: the API now keeps a cookie between the two.
- **Security:** the first GitHub or Google sign-in to an account that had only a password now removes that password, ends its sessions and turns off its API keys, and says so. Nobody had verified the email, so someone else could have registered the address and kept access. Accounts already linked to GitHub are not changed.
- Sign in with Google, next to GitHub. Set `STUDIO_GOOGLE_CLIENT_ID` and `STUDIO_GOOGLE_CLIENT_SECRET`; the redirect address to register with Google is `<STUDIO_API_BASE_URL>/api/v1/auth/oauth/google/callback`. It has not been tried against Google yet.
- One account can be linked to both GitHub and Google, and stays linked when the email changes there. Links moved from `users` to a new table, `oauth_identities`; the migration copies them. **The previous release does not run on the new schema**: to roll back, run `alembic downgrade e5b2f08a6c31` with this release before switching.
- Cancelling at GitHub, or using a provider that is not set up, returns you to the sign-in page with a message. Both used to show raw JSON.
- Datasets can be imported from Hugging Face by name or link: images, audio and text with classes, translations and tables. Only public datasets. The worker needs to reach `datasets-server.huggingface.co` and `huggingface.co`, which redirects to its download servers. New dependency: `pyarrow`.
- The built-in MNIST, FashionMNIST and KMNIST datasets import again. Each has 60,000 images, and ingest refused archives of more than 50,000 files. The limit is now 100,000, for uploads too.
- The builder shows `bias` and `affine` as on when they are not set, which is what PyTorch does. It showed them as off.
- Image classifiers can start from ImageNet weights: two new templates, ResNet-18 and ResNet-50, and a `PretrainedBackbone` layer in the builder. The network is frozen by default, so only your last layer is trained. The training worker downloads the weights once from `download.pytorch.org` (which redirects to another PyTorch address), checks them and keeps them in object storage, so it needs internet access the first time. If they can't be fetched, the run fails and says so.
- The prediction inspector works for segmentation and detection models: it paints the mask or draws the boxes on your image. `predict-sample` returns `overlay_png` and `regions`, or `boxes`.
- Following a link or using the command palette asks before unsaved model edits are lost, in the builder and in the code editor.
- The assistant can set a sweep's time and memory limit per trial.
- An infinite validation loss on clean data is diagnosed as divergence, with a lower learning rate as the fix. It was called a data problem.

## 2026-12-30

### Read before upgrading

- **Beat must be running** for interrupted assistant plans to be closed without someone opening the conversation.
- **A segmentation or detection model needs a matching dataset.** Starting, reproducing or tuning with another one returns 422. Models with these tasks used to train as classifiers on image folders. The same holds for a seq2seq model and a table without source and target text columns.
- **A zip with `images/` and `masks/` pairs, or a COCO `annotations.json`, is read as labelled data.** A wrong one is refused with the reason. Datasets already ingested keep their kind.
- **`/predict` returns `argmax` and `probabilities` as `null` for outputs with one answer per pixel or cell.** They were taken along the wrong axis.
- **Sweeps count towards the daily training-minutes quota.**
- **Sandbox output is limited** to the last 1 MiB of each stream, and a run's stored log to 200,000 lines. Both say so when cut.

### Added

- Segmentation (mIoU) and object detection (mAP@0.5) training on your own images, from scratch, with a template each.
- Text-to-text (seq2seq) training on a CSV with a source and a target text column, from scratch, with a template. It reports token accuracy and exact match of the model's own answers. The prediction inspector takes text and answers in text.
- A canvas view in the model builder: drag layers and connections, residual and concat branches, undo and redo. Invalid connections are refused with the reason. The list view edits branches too.
- `Slice` and `TransformerDecoderLayer` in the model graph and builder. `Linear` also applies to sequences.
- Progress within an epoch on the run page: step, loss, samples per second, time left.
- `STUDIO_TRAINING_MAX_SECONDS` limits how long one run may train. Off by default.
- Time and memory limits per sweep trial, and a retry for a failed sweep (`POST /api/v1/hpo-studies/{study_id}/retry`).
- Runs record the trainer's installed packages.
- Alerts on missing and out-of-range input values. Alerts carry an AI explanation when a key is set and quota is left; the alert is sent first.
- Generated documents are marked when their sources have changed.
- The image gallery can be filtered by label, and every chart downloads as PNG. The AI dataset report includes the charts and can be printed.
- Images can be sent to a deployed endpoint as nested lists.
- Explainers for Add, Concat and Slice.

### Changed

- The default API limit is 300 requests a minute per user, up from 100. Fast use of the web app could reach the old one. `STUDIO_RATE_LIMIT_API_PER_MINUTE` sets it.

### Fixed

- Assistant plans interrupted by a server stop are closed, with the running step marked as outcome unknown.
- Compaction no longer separates a tool call from its result.
- An open WebSocket loses access within a minute of a revoked key, a removed member or a deleted project.
- A code comment must point at a model version of the project.
- Stopping a stopped run again finishes a cancellation that was interrupted.
- Cancelling a dataset ingest, fetch or explanation job stops it while it runs.
- Drift alerts are stored before the AI is asked, no longer repeat within 6 hours, and are emailed.
- Splits made before the AI report was ready now receive it.
- Histograms of columns with spaces or punctuation in their names load again.
- The `/status` page works in a production build. It always showed the API as unreachable. The web container needs `STUDIO_API_INTERNAL_URL`, which `compose.prod.yaml` sets.

## 2026-12-29

- **MinIO now comes from `pgsty/minio` and `pgsty/mc`,** a community-maintained fork, at fixed releases. `minio/minio` and `minio/mc` can no longer be downloaded from Docker Hub. The new server read a volume written by the old image, with its version history; back up a production volume before switching.
- Next.js 16.3.8 to 16.4.6 and Vite 8.1.5 to 8.1.7, which fix three critical vulnerabilities.
- Security updates in the API: certifi, dnspython, filelock, Pillow (12.3.0 to 13.0.0) and setuptools.

## 2026-12-28

Changes since commit `3c095a1`, including work not yet committed.

### Read before upgrading

- **Run the database migrations.** There are two: `a7c3e91d4f20` (a `mar_key` column on deployment builds) and `e5b2f08a6c31` (`model_version_id` on HPO studies, `reason` on HPO trials). All new columns are nullable. Use `pnpm db:migrate`; the compose stack migrates on API start.
- **API keys work in one project only.** A key sees no other project, on REST and on WebSocket tickets.
- **API keys cannot do account actions.** These need a sign-in and return 403: create a project, update your profile, accept an invitation, create or revoke API keys, invite, change or remove members, delete a project, create or revoke endpoint keys.
- **API keys cannot approve the assistant's actions or remove an approval step.** Approving a plan, turning on automatic approval (`auto_approve_agent`) and turning off production approval (`require_prod_approval`) need a sign-in and return 403. So does moving a model to production while production approval is on, also through the assistant. A key can still reject a plan, edit its steps, and change both settings the other way.
- **Job access follows current membership.** Creating a job no longer gives a lasting right to it. Viewers cannot cancel a project's jobs.
- **Unknown HPO parameter names are rejected** with 422. A study on your own model accepts `lr`, `epochs` and `batch_size`; a study without one also accepts `hidden_dim`.
- **HPO objective:** `minimize` now optimizes `val_loss`, `maximize` optimizes `val_accuracy`. An older `minimize` study that optimized accuracy can no longer be promoted; run it again.
- **The development JWT secret is refused outside `dev`.** With `STUDIO_ENV` set to anything else, a `STUDIO_JWT_SECRET` starting with `dev-only-` stops the app at startup.
- **Dataset URLs must point at a public address.** Localhost and private networks are refused, including after a redirect. A server that compresses the file although asked not to is refused. A download stops after 2 hours. For local development only: `STUDIO_FETCH_ALLOW_PRIVATE_HOSTS=true`.
- **A redeploy no longer takes the endpoint down.** The deployment keeps reporting the old registry version until the new build is activated.
- **A production install needs more settings.** `STUDIO_CORS_ORIGINS`, `STUDIO_WEB_BASE_URL` and `STUDIO_API_BASE_URL` are now required, and object storage needs its own host name. The stack is single-host. Read [infra/ansible/README.md](infra/ansible/README.md).
- **Oversized or unsafe output files fail the job.** The per-file limit is `STUDIO_SANDBOX_MAX_OUTPUT_BYTES` (1 GiB). Parsed result and metrics files are limited to 32 MiB.
- **The production stack has a new service, `sandbox-broker`,** and needs Docker Engine 26 or newer. Run Ansible with the new `image_tag` before `deploy.yaml`. A rollback to an older release needs that release's compose file. Each user job is now limited to 2 GB of memory and 2 CPUs by default. Read [infra/ansible/README.md](infra/ansible/README.md).
- **An unknown `STUDIO_SANDBOX_MODE` stops the app at startup.** It used to mean `subprocess`.
- **`pnpm stack:up` starts infrastructure only.** It no longer starts the API, worker, beat or web containers.
- **The web container has no source mount.** For live editing in the Docker dev stack run `docker compose -f infra/compose.dev.yaml watch web`.
- **A refresh token rotated at most 10 s ago is accepted again.** `STUDIO_REFRESH_REUSE_GRACE_SECONDS=0` turns this off. A stolen token used inside that window is not flagged at once. Logout now ends every token of that sign-in.

### Added

- Audio, video and single-image ingest, with statistics and waveforms for audio.
- An audio classifier template, its trainer and audio input in the prediction inspector.
- HPO on your own model version, using the real trainer, from the API and the Tune page: model and version, search space, live trials, cancel and promote. Failed trials say why.
- `job_id` on HPO study responses, and an `hpo.created` event.
- A banner in the web app while the server cannot be reached or the session cannot be renewed. It retries and reloads what failed.
- A TorchServe `.mar` archive per build, with a download route.
- `GET /conversations/{id}/plans`, so a waiting plan survives a reload and is visible to teammates.
- `Custom` IR nodes: a layer the parser does not know no longer makes a file unparseable. Code generation refuses it.
- Narrow-screen layout for the web app.
- `pnpm dev:worker`, `dev:beat`, `db:migrate` and `test:ir`; a `test` image target used by `make test`; an API healthcheck that the worker and beat wait for; Mailpit wired to the compose stack.
- Container-sandbox tests and a CI step for them.
- `broker` sandbox mode, used by the production stack.

### Changed

- Every run of user or generated code goes through one sandbox module. Container mode now sets a non-root user, drops capabilities, uses a read-only root and limits processes and swap.
- Pausing saves optimizer, scaler and best-score state, so a resumed run continues from the same state.
- Malformed, non-finite or wrongly shaped prediction inputs return 422 instead of a server error. The self-host bundle and the TorchServe handler behave the same way. The handler has not been run in a real TorchServe.
- Refresh and logout have their own rate limits, per refresh token and per IP, not the sign-in limit.
- Training output is read in chunks: a line is cut at 4000 bytes, a progress bar keeps its last state, NUL characters are replaced, and the kept log tail is bounded. Log lines are stored in batches.
- A non-finite validation loss ends a run as diverged. NaN and infinite metric points are not stored. A repeated metric point overwrites the old one.
- Deployed models run in sandboxes, not in the API process: at most 4 per API process, stopped after 10 idle minutes. Waiting for a model and the prediction together are limited to 50 seconds, the forward pass itself to 20. When no sandbox is available the endpoint answers 503 `sandbox.unavailable`, after a timeout 500 `sandbox.timeout`. A batch whose output is too large gets a 422.
- Rollback supersedes a build in flight and leaves a stopped endpoint stopped.
- A cancelled build never goes live. When two redeploys overlap, the newer one wins. A stopped endpoint stays stopped if it was stopped during a build.
- Drift and alert checks also run during a redeploy.
- A sweep in which no trial finishes now fails its job. Promoting a built-in-network sweep to a regression model returns 422.
- The assistant's stop, pause and resume tools go through the run routes. Each tool call uses its own database session.
- The Runs, project overview and Deploy pages update live. The Tune page shows load and input errors.
- The web app shell no longer scrolls as a whole page.
- Production setup: one host, beat included, all `.env` settings reach the API, worker and beat, buckets (backups too) are versioned.
- The upload allow-list is derived from what ingest can read.
- `dev:api`, `lint:api`, `typecheck:api`, `test:api` and `gen:api` now run from `apps/api`.
- The runtime image no longer stores the virtual environment twice.

### Fixed

- Running jobs send a heartbeat, so long epochs are not reaped as dead.
- Lost queue messages are sent again.
- A job's outcome and the row it drives are saved in one transaction.
- A resume that cannot be queued leaves the run paused.
- Only a 401 from refresh signs the user out. Outages, 429 and server errors keep the session. Browser tabs take turns refreshing and follow each other's sign-in and sign-out.
- 429 and 500 answers carry CORS headers, so the web app can read them.
- A sign-in or sign-up submitted before the page's JavaScript has loaded is replayed after it loads, not sent as a plain form request.
- The live-update socket retries when its first connection fails.
- Checkpoint files are uploaded in an order that leaves a run resumable if the worker dies between two. A pause no longer adds a second artifact row for the same file.
- A build that was reaped or superseded cannot be activated.
- Completing an upload again after a quota refusal returns 409. A wrong part list, or one that repeats a part, returns 422 and can be retried.
- A process left behind by training code no longer blocks the end, stop or pause of a run.
- NaN in the validation data is diagnosed as a data problem, not as a learning rate that is too high.
- Running a build job twice no longer loses the version to roll back to.
- Requests that arrive together load a deployed model once.
- A new sign-in token is no longer refused when the server clock steps back slightly.
- A message sent, or a run diagnosis posted, while a plan waits for approval no longer breaks the conversation. The history is made valid before each model request, which also repairs conversations already affected.
- Conversation messages keep their order when the server clock steps back.
- A plan can be approved or rejected only once, also when two people answer at the same moment.
- Only one worker handles a run at a time, and checkpoints are written atomically.
- Overlapping dataset uploads no longer mix their files, and two requests cannot get the same version number.
- Charts show on split dataset versions.
- A cancel can no longer be overwritten by a worker claiming the job.
- A dead or cancelled job no longer leaves its run, build, study or dataset version "running".
- A failed database restore is reported as failed.
- Predictions stamped ahead of the host clock are counted by monitoring.
- Pause, resume and stop no longer overwrite each other's run status.
- The test suite uses local test settings whatever the shell or `.env` says.

### Security

- Dataset URL downloads cannot reach private or cloud-internal addresses (SSRF).
- The public development JWT secret is refused outside `dev`.
- API keys are limited to their project at the database session, for every route.
- Ids in request bodies are checked against the project. A foreign id answers like one that does not exist.
- The agent's tools check project ownership.
- In the production stack, user and generated code runs in containers without network, secrets or write access to the application. Before, training code there could read the database password and signing key and reach every service.
- Files written by sandboxed code are read without following links, and are size-capped.
