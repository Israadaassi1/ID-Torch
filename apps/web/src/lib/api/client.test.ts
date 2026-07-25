// @vitest-environment jsdom
import { describe, expect, it } from "vitest";

import { errorMessage } from "@/lib/api/client";

describe("errorMessage", () => {
  it("returns the message from an API error envelope", () => {
    expect(
      errorMessage({ error: { code: "validation.failed", message: "Name is required." } }),
    ).toBe("Name is required.");
  });

  it("falls back to the error code when the envelope has no message", () => {
    expect(errorMessage({ error: { code: "resource.not_found" } })).toBe(
      "resource.not_found",
    );
  });

  it("returns a generic message for anything that isn't an error envelope", () => {
    expect(errorMessage(new Error("boom"))).toBe("Something went wrong.");
    expect(errorMessage("boom")).toBe("Something went wrong.");
    expect(errorMessage(null)).toBe("Something went wrong.");
    expect(errorMessage(undefined)).toBe("Something went wrong.");
    expect(errorMessage({ detail: "not our envelope" })).toBe("Something went wrong.");
  });
});
