import { describe, expect, it } from "vitest";

import { formatConfigPatch, normalizeCodeRefs, normalizeFixes } from "./run-diagnosis";

describe("normalizeFixes", () => {
  it("passes structured fixes through", () => {
    expect(normalizeFixes([{ title: "Lower the learning rate", detail: "Try 1e-4." }])).toEqual([
      { title: "Lower the learning rate", detail: "Try 1e-4." },
    ]);
  });

  it("tolerates bare strings from older rows", () => {
    expect(normalizeFixes(["Reduce the batch size"])).toEqual([
      { title: "Reduce the batch size" },
    ]);
  });

  it("omits an empty detail rather than rendering a blank line", () => {
    expect(normalizeFixes([{ title: "Add gradient clipping", detail: "" }])).toEqual([
      { title: "Add gradient clipping" },
    ]);
  });

  it("drops malformed entries instead of throwing", () => {
    expect(normalizeFixes([{ detail: "no title" }, null, 42, { title: "ok" }])).toEqual([
      { title: "ok" },
    ]);
  });

  it("is empty for non-array input", () => {
    expect(normalizeFixes(null)).toEqual([]);
    expect(normalizeFixes(undefined)).toEqual([]);
    expect(normalizeFixes("not an array")).toEqual([]);
  });

  it("picks up a config_patch (FR-9.1 applyable plan) on the fix it belongs to", () => {
    expect(
      normalizeFixes([
        { title: "Lower the learning rate", detail: "", config_patch: { lr: 0.0001 } },
        { title: "Add gradient clipping" },
      ]),
    ).toEqual([
      { title: "Lower the learning rate", configPatch: { lr: 0.0001 } },
      { title: "Add gradient clipping" },
    ]);
  });

  it("ignores a malformed config_patch instead of passing it through", () => {
    expect(normalizeFixes([{ title: "x", config_patch: "not an object" }])).toEqual([
      { title: "x" },
    ]);
    expect(normalizeFixes([{ title: "x", config_patch: [1, 2] }])).toEqual([{ title: "x" }]);
  });
});

describe("formatConfigPatch", () => {
  it("joins each changed key and its new value", () => {
    expect(formatConfigPatch({ lr: 0.0001 })).toBe("lr=0.0001");
    expect(formatConfigPatch({ batch_size: 16, lr: 0.001 })).toBe("batch_size=16, lr=0.001");
  });
});

describe("normalizeCodeRefs", () => {
  it("passes a full ref through", () => {
    expect(
      normalizeCodeRefs([{ file: "model.py", line: 5, note: "Check in_features here." }]),
    ).toEqual([{ file: "model.py", line: 5, note: "Check in_features here." }]);
  });

  it("defaults a missing line to null and a missing note to undefined", () => {
    expect(normalizeCodeRefs([{ file: "model.py" }])).toEqual([
      { file: "model.py", line: null, note: undefined },
    ]);
  });

  it("drops a ref with no file — there's nothing to point at", () => {
    expect(normalizeCodeRefs([{ line: 5, note: "orphaned" }])).toEqual([]);
  });

  it("drops malformed entries instead of throwing", () => {
    expect(normalizeCodeRefs([null, 42, "nope", { file: "" }, { file: "ok.py" }])).toEqual([
      { file: "ok.py", line: null, note: undefined },
    ]);
  });

  it("ignores a non-numeric line and a non-string note rather than passing them through", () => {
    expect(normalizeCodeRefs([{ file: "model.py", line: "5", note: 7 }])).toEqual([
      { file: "model.py", line: null, note: undefined },
    ]);
  });

  it("is empty for non-array input", () => {
    expect(normalizeCodeRefs(null)).toEqual([]);
    expect(normalizeCodeRefs(undefined)).toEqual([]);
  });
});
