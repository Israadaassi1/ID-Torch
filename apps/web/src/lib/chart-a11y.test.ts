import { describe, expect, it } from "vitest";

import { chartSummary, chartTable, seriesStats } from "./chart-a11y";

const loss = { label: "train/loss", points: [[1, 0.9], [2, 0.5], [3, 0.21], [4, 0.3]] as const };

describe("seriesStats", () => {
  it("finds first, last, min and max with where they occurred", () => {
    const [s] = seriesStats([loss]);
    expect(s).toMatchObject({ count: 4, first: 0.9, last: 0.3, min: 0.21, minAt: 3, max: 0.9, maxAt: 1 });
  });
  it("skips empty series", () => {
    expect(seriesStats([{ label: "empty", points: [] }, loss]).map((s) => s.label)).toEqual(["train/loss"]);
  });
});

describe("chartSummary", () => {
  it("summarises each series in a sentence", () => {
    expect(chartSummary([loss], (v) => v.toFixed(2))).toBe(
      "train/loss: 4 points, from 0.90 to 0.30; lowest 0.21 at step 3, highest 0.90 at step 1.",
    );
  });
  it("handles a single point and no data", () => {
    expect(chartSummary([{ label: "acc", points: [[1, 0.5]] }], (v) => v.toFixed(1))).toBe("acc: 1 point, value 0.5.");
    expect(chartSummary([])).toBe("No data yet.");
    expect(chartSummary([{ label: "x", points: [] }])).toBe("No data yet.");
  });
  it("formats the x axis when given a formatter, for charts whose x is not a step", () => {
    // A dataset time-series chart passes epoch milliseconds as x; without this
    // the spoken fallback would read "at step 1704067200000".
    const stamps = {
      label: "sales",
      points: [[1704067200000, 5], [1704153600000, 2]] as const,
    };
    expect(
      chartSummary([stamps], (v) => v.toFixed(0), (x) => new Date(x).toISOString().slice(0, 10)),
    ).toBe("sales: 2 points, from 5 to 2; lowest 2 at 2024-01-02, highest 5 at 2024-01-01.");
  });
  it("still says 'step N' when no x formatter is given", () => {
    expect(chartSummary([loss], (v) => v.toFixed(2))).toContain("at step 3");
  });
});

describe("chartTable", () => {
  it("aligns series on the union of steps with nulls for gaps", () => {
    const table = chartTable([
      { label: "train", points: [[1, 0.9], [3, 0.5]] },
      { label: "val", points: [[2, 0.8], [3, 0.6]] },
    ]);
    expect(table.columns).toEqual(["train", "val"]);
    expect(table.rows).toEqual([
      { x: 1, values: [0.9, null] },
      { x: 2, values: [null, 0.8] },
      { x: 3, values: [0.5, 0.6] },
    ]);
    expect(table.truncated).toBe(0);
  });
  it("sorts steps that arrive out of order", () => {
    const table = chartTable([{ label: "a", points: [[3, 1], [1, 2]] }]);
    expect(table.rows.map((r) => r.x)).toEqual([1, 3]);
  });
  it("keeps only the most recent rows and reports how many were dropped", () => {
    const points = Array.from({ length: 10 }, (_, i) => [i, i] as const);
    const table = chartTable([{ label: "a", points }], 4);
    expect(table.rows.map((r) => r.x)).toEqual([6, 7, 8, 9]);
    expect(table.truncated).toBe(6);
  });
});
