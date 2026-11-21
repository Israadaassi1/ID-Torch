import { describe, expect, it } from "vitest";

import { runControlError } from "./run-controls";

/** An ApiError as `@/lib/api/client` recognises it. */
const apiError = (message: string) => ({ error: { code: "resource.conflict", message } });

describe("runControlError", () => {
  it("returns null when no control has failed", () => {
    expect(runControlError({})).toBeNull();
    expect(runControlError({ stop: null, pause: undefined, resume: null })).toBeNull();
  });

  it("names which control failed, not just why", () => {
    expect(runControlError({ stop: apiError("Run already finished.") })).toBe(
      "Could not stop this run: Run already finished.",
    );
    expect(runControlError({ pause: apiError("Run is not running.") })).toBe(
      "Could not pause this run: Run is not running.",
    );
    expect(runControlError({ resume: apiError("Run is not paused.") })).toBe(
      "Could not resume this run: Run is not paused.",
    );
  });

  it("falls back to a generic reason for a non-API failure", () => {
    // A network-level rejection has no ApiError envelope to read.
    expect(runControlError({ stop: new Error("socket hang up") })).toBe(
      "Could not stop this run: Something went wrong.",
    );
  });

  it("reports one message when several errors linger, in UI order", () => {
    // Stale errors can coexist: a failed pause stays in react-query's cache
    // while the user then tries resume. The controls are mutually exclusive on
    // status, so showing the first in UI order is the predictable choice.
    const message = runControlError({
      stop: apiError("stop failed"),
      pause: apiError("pause failed"),
      resume: apiError("resume failed"),
    });
    expect(message).toBe("Could not resume this run: resume failed");
  });
});
