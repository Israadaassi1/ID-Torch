import { describe, expect, it } from "vitest";

import {
  SPLIT_PRESETS,
  approxCounts,
  percentsFromSplits,
  splitProblem,
  stratifyAvailability,
  strategyFromSplits,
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

describe("strategyFromSplits", () => {
  it("reads a stratified version back as stratified", () => {
    expect(strategyFromSplits({ strategy: "stratified" })).toBe("stratified");
  });

  it("treats a version with no strategy field as hashed by row position", () => {
    // Every version created before the strategy field existed was assigned
    // that way, and the API still defaults to it — so this is a fact about
    // those versions, not a guess.
    expect(strategyFromSplits({ seed: 42 })).toBe("hash_by_index");
    expect(strategyFromSplits(null)).toBe("hash_by_index");
    expect(strategyFromSplits(undefined)).toBe("hash_by_index");
  });

  it("does not take an unrecognized strategy for stratified", () => {
    expect(strategyFromSplits({ strategy: "something_else" })).toBe("hash_by_index");
  });
});

describe("stratifyAvailability", () => {
  it("allows it when a tabular label column has known classes", () => {
    const result = stratifyAvailability(
      { label_column: "species", class_counts: { a: 10, b: 4 } },
      { kind: "csv" },
    );
    expect(result).toEqual({ available: true, reason: null });
  });

  it("allows it for a folder-per-class image version", () => {
    expect(
      stratifyAvailability({}, { kind: "image_folder", class_counts: { cats: 5, dogs: 5 } })
        .available,
    ).toBe(true);
  });

  it("refuses it when no classes were recorded, with a reason", () => {
    // The continuous-target case: the profiler records class_counts only for
    // a bounded set of label values, so its absence is the signal.
    const result = stratifyAvailability({ label_column: "price" }, { kind: "csv" });
    expect(result.available).toBe(false);
    expect(result.reason).toContain("known set of classes");
  });

  it("refuses it when class_counts is present but empty", () => {
    expect(
      stratifyAvailability({ label_column: "x", class_counts: {} }, null).available,
    ).toBe(false);
  });

  it("refuses it when there are classes but no label column to balance on", () => {
    // Tabular needs both: which column, and what its classes are.
    expect(stratifyAvailability({ class_counts: { a: 1 } }, null).available).toBe(false);
  });

  it("survives missing summary and schema entirely", () => {
    expect(stratifyAvailability(null, null).available).toBe(false);
    expect(stratifyAvailability(undefined, undefined).available).toBe(false);
  });
});
