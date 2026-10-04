import { describe, expect, it } from "vitest";

import { resolveSelection } from "./selection";

describe("resolveSelection", () => {
  it("uses the URL when the user has not picked anything", () => {
    expect(resolveSelection("r1", null)).toBe("r1");
    expect(resolveSelection(null, null)).toBeNull();
  });

  it("lets a manual pick override the URL while the URL is unchanged", () => {
    expect(resolveSelection("r1", { id: "r2", urlAtPick: "r1" })).toBe("r2");
    expect(resolveSelection(null, { id: "r2", urlAtPick: null })).toBe("r2");
  });

  it("lets a new deep link win over an older manual pick", () => {
    expect(resolveSelection("r9", { id: "r2", urlAtPick: "r1" })).toBe("r9");
    expect(resolveSelection("r9", { id: "r2", urlAtPick: null })).toBe("r9");
  });

  it("falls back to no URL selection when the parameter is removed after a pick", () => {
    expect(resolveSelection(null, { id: "r2", urlAtPick: "r1" })).toBeNull();
  });
});
