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
# NOTE: the locked torch is the default CUDA build (~2 GB of nvidia-* wheels).
# For the `studio-worker-cpu` / api tier that is wasted weight — the intended
# optimization is a CPU-only torch via a uv index (docs/10 §3), which requires
# re-locking and is tracked separately. Until then this layer is large but
# fully cached across builds.
FROM base AS deps
COPY apps/api/pyproject.toml apps/api/uv.lock ./
COPY packages/ir /app/packages/ir
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# --- Runtime -----------------------------------------------------------------
FROM base AS runtime
# libgomp1 is required by torch; curl is used by the healthcheck;
# postgresql-client provides pg_dump/pg_restore for the worker's daily
# backup task (R1.4, studio_api/backups) — this image also runs the worker.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl postgresql-client \
    && rm -rf /var/lib/apt/lists/*

COPY --from=deps /app/apps/api/.venv /app/apps/api/.venv
COPY packages/ir /app/packages/ir
COPY apps/api /app/apps/api

# Install the editable project + ir package into the pre-built venv (deps
# already resolved above, so this is quick).
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

ENV PATH="/app/apps/api/.venv/bin:$PATH"
RUN useradd -m -u 10001 studio && chown -R studio:studio /app
USER studio
EXPOSE 8000

# Overridden by the worker service in compose.
CMD ["uvicorn", "studio_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
