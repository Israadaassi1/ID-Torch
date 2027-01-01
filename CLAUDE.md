# CLAUDE.md

ID-Torch. FastAPI + Celery API, Next.js web, a model IR package.
Read [ARCHITECTURE.md](ARCHITECTURE.md) for the design and [docs/STATUS.md](docs/STATUS.md) for what is unfinished.

## Layout

- `apps/api/src/studio_api/` - API, workers, one package per area
- `apps/api/tests/`, `apps/api/migrations/`, `apps/api/scripts/`
- `apps/web/` - Next.js. Read `apps/web/CLAUDE.md` before editing: this Next.js differs from older versions.
- `packages/ir/` - model IR, code to IR and back
- `infra/` - compose files, Ansible, monitoring

## Commands

Run from the repository root unless said otherwise. The `pnpm` API scripts call `python -m uv`, so uv must be installed into that Python (`python -m pip install uv`).

```sh
pnpm install
pnpm stack:up          # postgres, redis, minio, mailpit (needed by API tests)
pnpm db:migrate
pnpm dev:api           # and dev:worker, dev:beat, dev:web, one terminal each
pnpm lint:api && pnpm typecheck:api && pnpm test:api
pnpm test:ir
pnpm lint:web && pnpm typecheck:web && pnpm test:web
make test              # API tests in a container instead
```

`apps/api/.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` has every API dependency and can run pytest directly.

## Invariants

**Untrusted code**

- Run user-written or AI-generated code only through `sandbox_runner.resolve_launch` (`sandbox_runner.py`). Never import or `exec` it in the API or a worker.
- Create its directory with `sandbox_runner.workspace()`, not `tempfile`: in broker mode only the workspace root is visible to sandboxes.
- Stop it with `sandbox_runner.run` or `sandbox_runner.stop`, so containers are removed. If you start the process yourself, check `launch_failure` before blaming the user's code.
- `sandbox_broker.py` is root on the host in effect: standard library only, no settings or secrets, and callers never choose a Docker option.
- Read files that come back from a workspace only with `read_output` or `copy_output`. A direct `open` can follow a planted link.
- A script that runs in the sandbox must not import `studio_api` (see `training/train_script.py`).

**Run status**

- The API's pause and resume routes and the executor change a run's status with a conditional `UPDATE` on the current status (`_MAY_FOLLOW` in `training/executor.py`, `pause_run` in `runs/router.py`). `stop_run` does too. Do the same in new code, and publish `run.status` after the commit. The agent's run tools call these routes.

**Access control**

- Check membership with ORM selects on `ProjectMember` (`session.get`, `select`, join). `projects/scope.py` filters those for API keys. Raw SQL or a core table query would skip the filter.
- A session you open yourself has no key limit. Call `limit_to_project` on it (see `realtime/router.py`).
- Use `require_project_role` (`projects/deps.py`) for `/projects/{project_id}/...` routes. For by-id routes, load the object, then check membership.
- A credential that acts for a user carries `User.session_epoch` and is refused when it differs (`auth/deps.py`, `realtime/router.py`), or is revoked in `drop_unverified_access` (`auth/service.py`). Do one of these for a new kind.
- Ids in request bodies must be checked against the project. A foreign id must answer the same as a missing one.
- Every new writing route must be classified in `apps/api/tests/test_api_key_scope.py` (`KEY_ALLOWED`, `NO_USER`, or `_SIGNED_IN_ONLY` in `auth/deps.py`). A new by-id route also needs a row there.

**Jobs**

- A job kind is `queue.name`; the queue is `training`, `analysis` or `build`. Register with `@job_handler` and add new modules to `imports` in `jobs/celery_app.py`.
- A dataset layout with its own trainer is one entry in `LAYOUT_TRAINERS` (`training/trainers.py`). Every route that starts training calls `check_fit` first.
- A pretrained network is one entry in `BACKBONES` (`packages/ir/src/studio_ir/backbones.py`), one in `WEIGHTS` (`training/pretrained.py`) and one in `BACKBONES` in `apps/web/src/lib/ir.ts`. Generated model code never downloads weights.
- A job kind that drives a row with a status needs an entry in `_OWNERS` in `jobs/abandoned.py`.
- Handlers can run twice. Make them idempotent. Long handlers check `ctx.is_cancelled()`, and run blocking work with `ctx.run_in_thread` so that a cancel can stop it.

**Schema and contract**

- Keep one Alembic head. Migrations go in `apps/api/migrations/versions/`.
- `TRAIN_AUDIO`, `TRAIN_SEGMENTATION` and `TRAIN_DETECTION` are derived from `TRAIN_IMAGE` by string replacement (`training/train_script.py`, `_derive`), and `TRAIN_SEQ2SEQ` from `TRAIN_TEXT`. After editing a base trainer, keep each replaced anchor present exactly once; otherwise the import raises.
- After changing a route or response model, update the OpenAPI files:

```sh
# from apps/api
python -m uv run python scripts/check_openapi_contract.py     # first: see what breaks
python -m uv run python scripts/export_openapi.py ../web/openapi.json
cp ../web/openapi.json openapi-baseline.json
python -m uv run python scripts/check_openapi_contract.py
# from apps/web
pnpm exec openapi-typescript openapi.json -o src/lib/api/schema.d.ts
```

Do not use `scripts/update_openapi_baseline.py`: it re-sorts every key. After the copy, the second check compares the schema with itself, so read the output of the first one. `pnpm gen:api` does the export and the types, not the baseline.

## Tests

- Never run two pytest processes against one Postgres server. Each drops and recreates the database `studio_test` (`apps/api/tests/conftest.py`).
- Without Postgres, set `STUDIO_TEST_ALLOW_NO_DB=1` to run the pure tests. Database tests then fail.
- Tests use Redis db 15 by default and the same MinIO buckets as development.
- Container sandbox tests (`tests/test_sandbox_container.py`) skip unless `STUDIO_TEST_SANDBOX_IMAGE` is set.
- `tests/test_api_key_scope.py` fails when a route is unclassified, and when a `router.py` or `deps.py` opens its own session.

## Style

- Python: ruff (line length 100), `mypy --strict`. TypeScript: eslint, `tsc`.
- Errors: raise `ApiError(code, message, status)` (`errors.py`).
- Settings: `settings.py`, environment prefix `STUDIO_`.
