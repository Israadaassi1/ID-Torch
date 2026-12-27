import { describe, expect, it } from "vitest";

import { argsPreview, parseToolArgs, planToShow } from "./plan";

describe("parseToolArgs", () => {
  it("accepts a JSON object", () => {
    expect(parseToolArgs('{"epochs": 5, "lr": 0.001}')).toEqual({
      ok: true,
      value: { epochs: 5, lr: 0.001 },
    });
    expect(parseToolArgs("{}")).toEqual({ ok: true, value: {} });
  });
  it("rejects non-objects", () => {
    for (const text of ["[1,2]", "5", '"x"', "null", "true"]) {
      const r = parseToolArgs(text);
      expect(r.ok).toBe(false);
      if (!r.ok) expect(r.message).toMatch(/JSON object/);
    }
  });
  it("reports malformed JSON", () => {
    const r = parseToolArgs('{"a": ');
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.message).toMatch(/Not valid JSON/);
  });
});

describe("argsPreview", () => {
  it("says so when there are no arguments", () => {
    expect(argsPreview({})).toBe("no arguments");
  });
  it("shows short args in full and truncates long ones", () => {
    expect(argsPreview({ a: 1 })).toBe('{"a":1}');
    const long = argsPreview({ code: "x".repeat(500) }, 40);
    expect(long).toHaveLength(40);
    expect(long.endsWith("…")).toBe(true);
  });
});

describe("planToShow", () => {
  const pending = ["newest", "older"];

  it("shows the newest pending plan from the server", () => {
    expect(planToShow(null, "c1", pending)).toBe("newest");
  });

  it("keeps this tab's plan for its conversation even once it is no longer pending", () => {
    expect(planToShow({ conversationId: "c1", planId: "approved" }, "c1", [])).toBe("approved");
    expect(planToShow({ conversationId: "c1", planId: "mine" }, "c1", pending)).toBe("mine");
  });

  it("ignores this tab's plan in another conversation", () => {
    expect(planToShow({ conversationId: "c2", planId: "mine" }, "c1", pending)).toBe("newest");
  });

  it("shows nothing without a conversation or a pending plan", () => {
    expect(planToShow(null, null, pending)).toBeNull();
    expect(planToShow(null, "c1", [])).toBeNull();
    expect(planToShow(null, "c1", undefined)).toBeNull();
  });
});
