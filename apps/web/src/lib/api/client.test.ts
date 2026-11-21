// @vitest-environment jsdom
import { describe, expect, it } from "vitest";

import { errorDetails, errorMessage } from "@/lib/api/client";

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

describe("errorDetails", () => {
  it("returns the extra fields a sandbox-gate failure carries", () => {
    const err = {
      error: {
        code: "sandbox.failed",
        message: "Generated project failed the lint/test sandbox gate.",
        details: { lint_output: "F401 unused import", test_output: "" },
      },
    };
    expect(errorDetails(err)).toEqual({ lint_output: "F401 unused import", test_output: "" });
  });

  it("returns null when the envelope has no details", () => {
    expect(errorDetails({ error: { code: "resource.not_found", message: "Not found." } })).toBe(
      null,
    );
  });

  it("returns null when details is an empty object", () => {
    expect(
      errorDetails({ error: { code: "x", message: "y", details: {} } }),
    ).toBe(null);
  });

  it("returns null for anything that isn't an error envelope", () => {
    expect(errorDetails(new Error("boom"))).toBe(null);
    expect(errorDetails(null)).toBe(null);
  });
});
