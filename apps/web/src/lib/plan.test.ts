// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";

import { argsPreview, loadPendingPlan, parseToolArgs, savePendingPlan } from "./plan";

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

describe("pending plan storage", () => {
  afterEach(() => {
    sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("round-trips per conversation and clears on null", () => {
    savePendingPlan("c1", "p1");
    savePendingPlan("c2", "p2");
    expect(loadPendingPlan("c1")).toBe("p1");
    expect(loadPendingPlan("c2")).toBe("p2");
    savePendingPlan("c1", null);
    expect(loadPendingPlan("c1")).toBeNull();
    expect(loadPendingPlan("c2")).toBe("p2");
  });

  it("degrades quietly when storage throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(loadPendingPlan("c1")).toBeNull();
    expect(() => savePendingPlan("c1", "p1")).not.toThrow();
  });
});
