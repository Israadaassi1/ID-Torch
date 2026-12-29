import { create } from "zustand";

export const UNREACHABLE = "Can't reach the server.";

/** The server couldn't be asked, or couldn't answer. Shaped as both an Error and
 * the API's error envelope, because pages read either `.message` or
 * `errorMessage()`. */
export class UnavailableError extends Error {
  error: { code: string; message: string };

  constructor(reason = UNREACHABLE) {
    super(`${reason} Try again shortly.`);
    this.error = { code: "server.unavailable", message: this.message };
  }
}

/** Set while the server can't be reached, or the session can't be renewed for
 * any reason other than being signed out. */
export const useConnection = create<{ down: { reason: string; retryAt: number } | null }>(
  () => ({ down: null }),
);
