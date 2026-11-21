import { defineConfig } from "@playwright/test";

/** Browser E2E smoke suite (R1.7). Runs against a real API — CI starts
 * Postgres/Redis/MinIO plus the FastAPI app and `next start` before this;
 * locally, `pnpm dev:api` and `pnpm --filter web build && pnpm --filter web start`
 * (or `pnpm --filter web dev`) first. No webServer block here: CI needs the
 * API server running under uv, which this config can't start portably, so
 * both servers are the caller's responsibility either way. */
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: "list",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3000",
    trace: "retain-on-failure",
  },
});
