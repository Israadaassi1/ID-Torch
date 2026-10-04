import { describe, expect, it } from "vitest";

import { columnStats, formatStat, summaryFacts } from "./dataset-summary";

describe("formatStat", () => {
  it("groups integers and rounds fractions", () => {
    expect(formatStat(1234567)).toBe("1,234,567");
    expect(formatStat(3.14159265)).toBe("3.142");
    expect(formatStat(0)).toBe("0");
    expect(formatStat(-12.5)).toBe("-12.5");
  });
  it("uses exponent form for extremes so small values don't read as zero", () => {
    expect(formatStat(0.00001234)).toBe("1.23e-5");
    expect(formatStat(12345678.9)).toBe("1.23e+7");
  });
  it("renders missing and non-finite values as an em dash", () => {
    for (const v of [null, undefined, NaN, Infinity]) expect(formatStat(v)).toBe("—");
  });
});

describe("summaryFacts", () => {
  it("summarises a tabular dataset and flags duplicates", () => {
    const facts = summaryFacts({
      num_rows: 1000,
      num_columns: 5,
      duplicate_rows: 12,
      label_column: "target",
      class_counts: { a: 600, b: 400 },
    });
    expect(facts).toEqual([
      { label: "Rows", value: "1,000", warn: false },
      { label: "Columns", value: "5", warn: false },
      { label: "Duplicate rows", value: "12", warn: true },
      { label: "Label column", value: "target" },
      { label: "Classes", value: "2" },
    ]);
  });

  it("summarises an image dataset with ranges and color modes", () => {
    const facts = summaryFacts({
      profiled_images: 200,
      corrupted: 0,
      duplicate_groups: 3,
      width: { min: 28, max: 64, mean: 40.5 },
      height: { min: 28, max: 64, mean: 40.5 },
      modes: { RGB: 150, L: 50 },
    });
    const by = Object.fromEntries(facts.map((f) => [f.label, f]));
    expect(by["Corrupted"].warn).toBe(false);
    expect(by["Duplicate groups"].warn).toBe(true);
    expect(by["Width (px)"].value).toBe("28–64 (avg 40.5)");
    expect(by["Color modes"].value).toBe("RGB 150, L 50");
  });

  it("summarises a text dataset", () => {
    const facts = summaryFacts({
      non_empty_lines: 500,
      duplicate_lines: 0,
      chars_per_line: { min: 3, max: 120, mean: 41.2 },
    });
    expect(facts.map((f) => f.label)).toEqual(["Non-empty lines", "Duplicate lines", "Characters per line"]);
  });

  it("tolerates empty, null and malformed summaries", () => {
    expect(summaryFacts(null)).toEqual([]);
    expect(summaryFacts({})).toEqual([]);
    expect(summaryFacts({ profiled_images: 5, width: { min: null, max: null } }).map((f) => f.label)).toEqual([
      "Images profiled",
    ]);
  });
});

describe("columnStats", () => {
  it("reads per-column stats and nulls out bad numbers", () => {
    expect(
      columnStats({ numeric_stats: { age: { mean: 30, std: 5.5, min: 18, max: 90 }, bad: { mean: "x", std: null } } }),
    ).toEqual({
      age: { mean: 30, std: 5.5, min: 18, max: 90 },
      bad: { mean: null, std: null, min: null, max: null },
    });
  });
  it("returns an empty map when absent or malformed", () => {
    expect(columnStats(undefined)).toEqual({});
    expect(columnStats({ numeric_stats: 3 })).toEqual({});
    expect(columnStats({ numeric_stats: { x: 3 } })).toEqual({});
  });
});
