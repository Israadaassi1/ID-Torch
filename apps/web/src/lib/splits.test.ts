import { describe, expect, it } from "vitest";

import {
  SPLIT_PRESETS,
  approxCounts,
  percentsFromSplits,
  splitProblem,
  toFractions,
} from "./splits";

describe("splitProblem", () => {
  it("accepts every preset", () => {
    for (const preset of SPLIT_PRESETS) expect(splitProblem(preset.percents)).toBeNull();
  });
  it("requires a total of 100", () => {
    expect(splitProblem({ train: 70, val: 20, test: 20 })).toMatch(/total 100 \(now 110\)/);
  });
  it("rejects empty, fractional and oversized parts", () => {
    expect(splitProblem({ train: 100, val: 0, test: 0 })).toMatch(/train/);
    expect(splitProblem({ train: 70.5, val: 15, test: 14.5 })).toMatch(/train/);
    expect(splitProblem({ train: 98, val: 2, test: 0 })).toMatch(/test/);
    expect(splitProblem({ train: 99, val: 1, test: 0 })).toMatch(/train/);
  });
});

describe("toFractions", () => {
  it("converts to the API shape and sums to 1 within the server tolerance", () => {
    const f = toFractions({ train: 70, val: 15, test: 15 });
    expect(f.train.fraction).toBe(0.7);
    const sum = f.train.fraction + f.val.fraction + f.test.fraction;
    expect(Math.abs(sum - 1)).toBeLessThan(1e-6);
  });
});

describe("approxCounts", () => {
  it("always adds up to the total, absorbing rounding in train", () => {
    const c = approxCounts(101, { train: 70, val: 15, test: 15 });
    expect(c.train + c.val + c.test).toBe(101);
    expect(c).toEqual({ train: 71, val: 15, test: 15 });
  });
  it("handles an empty dataset", () => {
    expect(approxCounts(0, { train: 80, val: 10, test: 10 })).toEqual({
      train: 0,
      val: 0,
      test: 0,
    });
  });
});

describe("percentsFromSplits", () => {
  it("reads back what the API stored", () => {
    expect(
      percentsFromSplits({
        seed: 7,
        strategy: "hash_by_index",
        fractions: { train: 0.8, val: 0.1, test: 0.1 },
      }),
    ).toEqual({ percents: { train: 80, val: 10, test: 10 }, seed: 7 });
  });
  it("returns null when there are no usable fractions", () => {
    expect(percentsFromSplits(null)).toBeNull();
    expect(percentsFromSplits({})).toBeNull();
    expect(percentsFromSplits({ fractions: { train: "x" } })).toBeNull();
  });
});
