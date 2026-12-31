import { describe, expect, it } from "vitest";

import { chartKeys, deltaVerdict, formatDelta, metricRows, overlaySeries, type MetricsByRun } from "./compare";

const byRun: MetricsByRun = {
  a: [
    { split: "train", name: "loss", points: [[2, 0.5], [1, 0.9]] },
    { split: "val", name: "accuracy", points: [[1, 0.6], [2, 0.8]] },
    { split: "sys", name: "epoch_seconds", points: [[1, 10]] },
  ],
  b: [{ split: "val", name: "accuracy", points: [[1, 0.7]] }],
  c: [],
};

describe("chartKeys", () => {
  it("lists the overlay-worthy series that any run has, in display order", () => {
    expect(chartKeys(byRun)).toEqual(["train/loss", "val/accuracy"]);
  });
  it("overlays the text-to-text metrics", () => {
    const run = {
      a: ["token_accuracy", "exact_match"].map((name) => ({
        split: "val",
        name,
        points: [[1, 0.5]] as [number, number][],
      })),
    };
    expect(chartKeys(run)).toEqual(["val/token_accuracy", "val/exact_match"]);
  });

  it("overlays the segmentation and detection metrics", () => {
    const dense = {
      a: ["miou", "pixel_accuracy", "map50"].map((name) => ({
        split: "val",
        name,
        points: [[1, 0.5] as [number, number]],
      })),
    };
    expect(chartKeys(dense)).toEqual(["val/miou", "val/pixel_accuracy", "val/map50"]);
  });
  it("ignores empty series and system metrics", () => {
    expect(chartKeys({ a: [{ split: "val", name: "loss", points: [] }] })).toEqual([]);
    expect(chartKeys({ a: [{ split: "sys", name: "epoch_seconds", points: [[1, 1]] }] })).toEqual([]);
    expect(chartKeys({})).toEqual([]);
  });
});

describe("overlaySeries", () => {
  const names = { a: "baseline", b: "bigger-lr" };
  it("returns one series per run in run order, sorted by step", () => {
    const out = overlaySeries(byRun, names, ["a", "b", "c"], "train/loss");
    expect(out.map((s) => s.label)).toEqual(["baseline", "bigger-lr", "c"]);
    expect(out[0].points).toEqual([[1, 0.9], [2, 0.5]]);
  });
  it("keeps a run that lacks the metric as an empty series so colors stay aligned", () => {
    const out = overlaySeries(byRun, names, ["a", "b"], "train/loss");
    expect(out).toHaveLength(2);
    expect(out[1].points).toEqual([]);
  });
  it("falls back to a short id when a run has no known name", () => {
    expect(overlaySeries(byRun, {}, ["abcdefghijkl"], "val/loss")[0].label).toBe("abcdefgh");
  });
});

describe("metricRows", () => {
  const rows = metricRows(
    [
      { key: "val/accuracy", finals: { a: 0.8, b: 0.9, c: 0.7 } },
      { key: "val/loss", finals: { a: 0.5, b: 0.4 } },
      { key: "train/loss", finals: { a: 0.3 } },
    ],
    ["a", "b", "c"],
  );

  it("marks the best run: highest accuracy, lowest loss", () => {
    expect(rows[0].bestIndex).toBe(1);
    expect(rows[1].bestIndex).toBe(1);
  });

  it("reports deltas against the first run, leaving the baseline and gaps null", () => {
    expect(rows[0].deltas[0]).toBeNull();
    expect(rows[0].deltas[1]).toBeCloseTo(0.1);
    expect(rows[0].deltas[2]).toBeCloseTo(-0.1);
    expect(rows[1].deltas).toEqual([null, expect.closeTo(-0.1), null]);
  });

  it("does not crown a best run when fewer than two runs have the metric", () => {
    expect(rows[2].bestIndex).toBeNull();
    expect(rows[2].finals).toEqual([0.3, null, null]);
  });

  it("gives no deltas when the baseline run is missing the metric", () => {
    const r = metricRows([{ key: "val/loss", finals: { b: 0.4, c: 0.3 } }], ["a", "b", "c"])[0];
    expect(r.deltas).toEqual([null, null, null]);
    expect(r.bestIndex).toBe(2);
  });
});

describe("formatDelta / deltaVerdict", () => {
  it("formats signed differences with a real minus sign", () => {
    expect(formatDelta(0.031)).toBe("+0.0310");
    expect(formatDelta(-0.012)).toBe("−0.0120");
    expect(formatDelta(0.00001)).toBe("±0");
    expect(formatDelta(0)).toBe("±0");
  });
  it("judges direction per metric: lower loss is better, higher accuracy is better", () => {
    expect(deltaVerdict("val/loss", -0.1)).toBe("better");
    expect(deltaVerdict("val/loss", 0.1)).toBe("worse");
    expect(deltaVerdict("val/accuracy", 0.1)).toBe("better");
    expect(deltaVerdict("val/accuracy", -0.1)).toBe("worse");
    expect(deltaVerdict("val/accuracy", 0)).toBe("same");
  });
});
