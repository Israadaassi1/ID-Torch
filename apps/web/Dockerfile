# syntax=docker/dockerfile:1
# Build context MUST be the repo root (pnpm workspace: pnpm-lock.yaml and
# pnpm-workspace.yaml live there). `dev` target runs the dev server for the
# compose stack; `runner` is the production standalone `studio-web` image.

FROM node:22-slim AS base
ENV PNPM_HOME=/pnpm PATH="/pnpm:$PATH"
RUN corepack enable
WORKDIR /app

# --- Dependencies (cached until manifests/lockfile change) -------------------
FROM base AS deps
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY apps/web/package.json apps/web/package.json
RUN --mount=type=cache,target=/pnpm/store pnpm install --frozen-lockfile

# --- Dev server (used by infra/compose.dev.yaml) -----------------------------
FROM base AS dev
COPY --from=deps /app/node_modules ./node_modules
COPY --from=deps /app/apps/web/node_modules ./apps/web/node_modules
COPY . .
WORKDIR /app/apps/web
EXPOSE 3000
CMD ["pnpm", "dev"]

# --- Production build ---------------------------------------------------------
FROM deps AS build
COPY . .
# NEXT_PUBLIC_* is inlined into the client bundle at build time, so the public
# API URL must be a build arg (not a runtime env). Defaults to same-origin /api.
ARG NEXT_PUBLIC_API_URL=""
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}
RUN pnpm --filter web build

# --- Production runtime (standalone) -----------------------------------------
FROM node:22-slim AS runner
ENV NODE_ENV=production
WORKDIR /app
RUN useradd -m -u 10001 studio
# Next standalone output bundles a minimal server + only the needed deps.
COPY --from=build --chown=studio:studio /app/apps/web/.next/standalone ./
COPY --from=build --chown=studio:studio /app/apps/web/.next/static ./apps/web/.next/static
USER studio
EXPOSE 3000
CMD ["node", "apps/web/server.js"]
