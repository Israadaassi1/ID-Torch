# syntax=docker/dockerfile:1
# Build context MUST be the repo root — studio-api depends on the local
# path package packages/ir (see apps/api/pyproject.toml [tool.uv.sources]).
#
# Builds both studio-api and studio-worker-cpu: same image, different command.

FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/apps/api/.venv
# uv provides fast, lockfile-faithful dependency resolution.
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/
WORKDIR /app/apps/api

# --- Dependency layer: cached until the lockfile or the ir package changes ---
# torch is pinned to the PyTorch CPU index (pyproject.toml), so this layer
# carries the CPU wheel, not the CUDA ones. GPU workers would be a separate image.
FROM base AS deps
COPY apps/api/pyproject.toml apps/api/uv.lock ./
COPY packages/ir /app/packages/ir
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# --- Runtime -----------------------------------------------------------------
FROM base AS runtime-base
# libgomp1 is required by torch; curl is used by the healthcheck;
# postgresql-client provides pg_dump/pg_restore for the worker's daily
# backup task (R1.4, studio_api/backups) — this image also runs the worker.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl postgresql-client \
    && rm -rf /var/lib/apt/lists/*

# Create the user first and hand files over as they are copied: a later
# `chown -R /app` would store a second copy of the venv in its own layer.
# The two directories already exist (root-owned, from WORKDIR) and must be
# writable: uv, pytest and celery beat's schedule file write there.
RUN useradd -m -u 10001 studio && chown studio:studio /app /app/apps/api
COPY --from=deps --chown=studio:studio /app/apps/api/.venv /app/apps/api/.venv
COPY --chown=studio:studio packages/ir /app/packages/ir
COPY --chown=studio:studio apps/api /app/apps/api
USER studio

# Install the editable project + ir package into the pre-built venv (deps
# already resolved above, so this is quick).
RUN --mount=type=cache,target=/tmp/uv-cache,uid=10001,gid=10001 \
    UV_CACHE_DIR=/tmp/uv-cache uv sync --frozen --no-dev

ENV PATH="/app/apps/api/.venv/bin:$PATH"
EXPOSE 8000

# Overridden by the worker service in compose.
CMD ["uvicorn", "studio_api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# --- Tests (compose `test` service only) -------------------------------------
# Runtime plus the dev dependency group (pytest-asyncio, mypy, stubs).
FROM runtime-base AS test
RUN --mount=type=cache,target=/tmp/uv-cache,uid=10001,gid=10001 \
    UV_CACHE_DIR=/tmp/uv-cache uv sync --frozen
# A few contract tests read web sources and silently skip without them.
COPY apps/web/src /app/apps/web/src
CMD ["pytest", "-q"]

# Keep last: a build without --target must produce the runtime image.
FROM runtime-base AS runtime
# The client only, for the sandbox broker (compose.prod.yaml); no daemon.
COPY --from=docker:27-cli /usr/local/bin/docker /usr/local/bin/docker
# A new named volume mounted here takes this owner and mode: sandbox workspaces.
RUN mkdir -m 700 /app/sandbox-workspaces
