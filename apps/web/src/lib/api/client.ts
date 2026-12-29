"use client";

import createClient from "openapi-fetch";

import { API_URL, useAuth } from "@/lib/auth-store";
import { UNREACHABLE, UnavailableError, useConnection } from "@/lib/connection";
import type { paths } from "./schema";

/**
 * Typed API client (types generated from the FastAPI schema — `pnpm gen:api`).
 * Tokens are refreshed proactively before each request, so a 401 means
 * "session over", not "retry".
 */
export const api = createClient<paths>({ baseUrl: API_URL });

api.use({
  async onRequest({ request }) {
    const token = await useAuth.getState().ensureFreshToken();
    if (token) request.headers.set("authorization", `Bearer ${token}`);
    return request;
  },
  // fetch itself failed. Say so in words the pages can show.
  onError({ error }) {
    if ((error as Error | undefined)?.name === "AbortError") return;
    // Raised once per outage: replacing it on every failed request would keep
    // restarting the banner's retry timer.
    if (!useConnection.getState().down) {
      useConnection.setState({ down: { reason: UNREACHABLE, retryAt: Date.now() + 2_000 } });
    }
    return new UnavailableError();
  },
});

export type ApiError = {
  error: { code: string; message: string; details?: Record<string, unknown> };
};

export function errorMessage(err: unknown): string {
  if (err && typeof err === "object" && "error" in err) {
    const e = err as ApiError;
    return e.error.message ?? e.error.code;
  }
  return "Something went wrong.";
}

/** The structured extra fields an ApiError may carry (e.g. a sandbox
 * gate's lint_output/test_output) — null when there aren't any. */
export function errorDetails(err: unknown): Record<string, unknown> | null {
  if (err && typeof err === "object" && "error" in err) {
    const details = (err as ApiError).error.details;
    return details && Object.keys(details).length > 0 ? details : null;
  }
  return null;
}
