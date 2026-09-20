import { describe, expect, it } from "vitest";

import { normalizeFixes } from "./run-diagnosis";

describe("normalizeFixes", () => {
  it("keeps structured fixes and drops empty detail", () => {
    expect(
      normalizeFixes([
        { title: "Lower the learning rate", detail: "Try 1e-4." },
        { title: "Clip gradients", detail: "" },
      ]),
    ).toEqual([
      { title: "Lower the learning rate", detail: "Try 1e-4." },
      { title: "Clip gradients", detail: undefined },
    ]);
  });

  it("accepts bare strings", () => {
    expect(normalizeFixes(["Reduce batch size"])).toEqual([{ title: "Reduce batch size" }]);
  });

  it("ignores malformed entries and non-arrays", () => {
    expect(normalizeFixes([null, 3, {}, { title: 4 }])).toEqual([]);
    expect(normalizeFixes(undefined)).toEqual([]);
    expect(normalizeFixes({ title: "x" })).toEqual([]);
  });
});
