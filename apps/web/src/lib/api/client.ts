"use client";

import createClient from "openapi-fetch";

import { API_URL, useAuth } from "@/lib/auth-store";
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
});

export type ApiError = { error: { code: string; message: string } };

export function errorMessage(err: unknown): string {
  if (err && typeof err === "object" && "error" in err) {
    const e = err as ApiError;
    return e.error.message ?? e.error.code;
  }
  return "Something went wrong.";
}
