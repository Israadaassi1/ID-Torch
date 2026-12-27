import { describe, expect, it } from "vitest";

import { columnStats, formatDuration, formatStat, summaryFacts } from "./dataset-summary";

describe("formatDuration", () => {
  it("reads short clips in seconds and long totals in minutes or hours", () => {
    expect(formatDuration(0.5)).toBe("0.5 s");
    expect(formatDuration(1.0710204)).toBe("1.07 s");
    expect(formatDuration(45.23)).toBe("45.2 s");
    expect(formatDuration(185)).toBe("3 min 05 s");
    expect(formatDuration(7380)).toBe("2 h 03 min");
  });
  it("never shows 60 s or 60 min", () => {
    expect(formatDuration(59.97)).toBe("1 min 00 s");
    expect(formatDuration(3599.6)).toBe("1 h 00 min");
  });
  it("renders missing and negative values as an em dash", () => {
    for (const v of [null, undefined, NaN, -1]) expect(formatDuration(v)).toBe("—");
  });
});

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

  it("adds token statistics to a text dataset when present", () => {
    const facts = summaryFacts({
      non_empty_lines: 3,
      duplicate_lines: 0,
      total_tokens: 9,
      vocabulary_size: 7,
      tokens_per_line: { min: 2, max: 4, mean: 3 },
    });
    const by = Object.fromEntries(facts.map((f) => [f.label, f.value]));
    expect(by["Tokens"]).toBe("9");
    expect(by["Vocabulary size"]).toBe("7");
    expect(by["Tokens per line"]).toBe("2–4 (avg 3)");
  });

  it("summarises an audio dataset and warns on mixed sample rates", () => {
    const facts = summaryFacts({
      profiled_audio: 6,
      unprobed: 1,
      duplicate_groups: 0,
      total_duration_seconds: 7.5,
      duration_seconds: { min: 0.5, max: 5, mean: 1.5 },
      estimated_durations: 0,
      sample_rates: { "16000": 2, "22050": 2, "8000": 1 },
      channels: { "1": 4, "2": 1 },
      codecs: { pcm: 3, flac: 1, mp3: 1 },
    });
    const by = Object.fromEntries(facts.map((f) => [f.label, f]));
    expect(by["Clips profiled"].value).toBe("6");
    expect(by["Unreadable headers"].warn).toBe(true);
    expect(by["Total duration"].value).toBe("7.5 s");
    expect(by["Duration"].value).toBe("0.5 s–5 s (avg 1.5 s)");
    expect(by["Sample rates"]).toEqual({
      label: "Sample rates",
      value: "16000 Hz ×2, 22050 Hz ×2, 8000 Hz ×1",
      warn: true,
    });
    expect(by["Channels"].value).toBe("1 ch ×4, 2 ch ×1");
    // Zero frame-counted durations is not worth a row.
    expect(by["Estimated durations"]).toBeUndefined();
  });

  it("does not warn when every clip shares one sample rate", () => {
    const facts = summaryFacts({ profiled_audio: 2, sample_rates: { "16000": 2 } });
    expect(facts.find((f) => f.label === "Sample rates")?.warn).toBe(false);
  });

  it("summarises a video dataset", () => {
    const facts = summaryFacts({
      profiled_videos: 4,
      unprobed: 0,
      duplicate_groups: 0,
      total_duration_seconds: 5400,
      duration_seconds: { min: 60, max: 3000, mean: 1350 },
      frame_rate: { min: 24, max: 30, mean: 27 },
      resolutions: { "1920x1080": 3, "1280x720": 1 },
      codecs: { h264: 4 },
    });
    const by = Object.fromEntries(facts.map((f) => [f.label, f.value]));
    expect(by["Videos profiled"]).toBe("4");
    expect(by["Total duration"]).toBe("1 h 30 min");
    expect(by["Duration"]).toBe("1 min 00 s–50 min 00 s (avg 22 min 30 s)");
    expect(by["Frame rate (fps)"]).toBe("24–30 (avg 27)");
    expect(by["Resolutions"]).toBe("1920x1080 ×3, 1280x720 ×1");
    expect(by["Codecs"]).toBe("h264 ×4");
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
