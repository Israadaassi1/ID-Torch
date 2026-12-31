import { describe, expect, it } from "vitest";

import {
  bestEpoch,
  formatDuration,
  runProgress,
  sysGauges,
  type MergedSeries,
} from "./training-progress";

const series = (obj: Record<string, [number, number][]>): MergedSeries =>
  new Map(Object.entries(obj).map(([k, pts]) => [k, new Map(pts)]));

describe("runProgress", () => {
  const merged = series({
    "train/loss": [[1, 0.9], [2, 0.6], [3, 0.4]],
    "sys/epoch_seconds": [[1, 10], [2, 20], [3, 30]],
  });

  it("counts finished epochs and the fraction of the plan", () => {
    const p = runProgress(merged, 10, "running");
    expect(p.done).toBe(3);
    expect(p.total).toBe(10);
    expect(p.fraction).toBeCloseTo(0.3);
  });

  it("sums elapsed time and estimates the rest from the recent pace", () => {
    const p = runProgress(merged, 10, "running");
    expect(p.elapsedSeconds).toBe(60);
    // pace = mean(10, 20, 30) = 20s/epoch; 7 epochs left.
    expect(p.etaSeconds).toBe(140);
  });

  it("uses only the latest epochs for the pace", () => {
    const m = series({
      "train/loss": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1]],
      "sys/epoch_seconds": [[1, 100], [2, 100], [3, 10], [4, 10], [5, 10]],
    });
    expect(runProgress(m, 10, "running").etaSeconds).toBe(50); // 5 left × 10s
  });

  it("has no ETA unless the run is active", () => {
    for (const status of ["paused", "succeeded", "failed", "stopped", "queued"]) {
      expect(runProgress(merged, 10, status).etaSeconds).toBeNull();
    }
    expect(runProgress(merged, 10, "starting").etaSeconds).not.toBeNull();
  });

  it("has no ETA once every planned epoch is done", () => {
    expect(runProgress(merged, 3, "running").etaSeconds).toBeNull();
    expect(runProgress(merged, 3, "running").fraction).toBe(1);
  });

  it("caps the fraction at 1 if the run reports more epochs than planned", () => {
    expect(runProgress(merged, 2, "succeeded").fraction).toBe(1);
  });

  it("copes with an unknown or invalid epoch total", () => {
    for (const bad of [undefined, null, 0, -4, NaN, "5"]) {
      const p = runProgress(merged, bad, "running");
      expect(p.total).toBeNull();
      expect(p.fraction).toBeNull();
      expect(p.etaSeconds).toBeNull();
      expect(p.done).toBe(3);
    }
  });

  it("copes with no data at all", () => {
    expect(runProgress(new Map(), 5, "queued")).toEqual({
      done: 0,
      total: 5,
      fraction: 0,
      elapsedSeconds: null,
      etaSeconds: null,
    });
  });

  it("handles a resumed run whose first epoch is not 1", () => {
    const m = series({ "train/loss": [[6, 0.2], [7, 0.1]], "sys/epoch_seconds": [[6, 12], [7, 12]] });
    const p = runProgress(m, 10, "running");
    expect(p.done).toBe(7);
    expect(p.etaSeconds).toBe(36);
  });
});

describe("formatDuration", () => {
  it("formats seconds, minutes and hours", () => {
    expect(formatDuration(0)).toBe("0s");
    expect(formatDuration(38.4)).toBe("38s");
    expect(formatDuration(59.6)).toBe("1m 00s");
    expect(formatDuration(245)).toBe("4m 05s");
    expect(formatDuration(3900)).toBe("1h 05m");
  });
  it("never goes negative", () => {
    expect(formatDuration(-5)).toBe("0s");
  });
});

describe("bestEpoch", () => {
  const m = series({
    "val/accuracy": [[1, 0.5], [2, 0.93], [3, 0.9]],
    "val/loss": [[1, 0.9], [2, 0.3], [3, 0.35]],
  });

  it("finds the highest accuracy and the epoch it happened at", () => {
    expect(bestEpoch(m, "accuracy")).toEqual({ series: "val/accuracy", epoch: 2, value: 0.93, latest: 0.9 });
    expect(bestEpoch(m, "val/accuracy")?.epoch).toBe(2);
  });

  it("finds the series behind a best_metric name such as val_miou", () => {
    const dense = series({ "val/miou": [[1, 0.2], [2, 0.7]], "val/loss": [[1, 1], [2, 0.5]] });
    expect(bestEpoch(dense, "val_miou")).toMatchObject({ series: "val/miou", value: 0.7 });
  });

  it("treats losses and errors as lower-is-better", () => {
    expect(bestEpoch(m, "val/loss")).toMatchObject({ epoch: 2, value: 0.3, latest: 0.35 });
    expect(bestEpoch(series({ "val/mse": [[1, 5], [2, 2], [3, 3]] }), "mse")).toMatchObject({ epoch: 2, value: 2 });
  });

  it("falls back to sensible defaults when the named series is missing", () => {
    expect(bestEpoch(m, "f1")?.series).toBe("val/accuracy");
    expect(bestEpoch(m, null)?.series).toBe("val/accuracy");
    expect(bestEpoch(series({ "val/loss": [[1, 0.9], [2, 0.4]] }))?.epoch).toBe(2);
  });

  it("returns null when there is nothing to rank", () => {
    expect(bestEpoch(new Map())).toBeNull();
    expect(bestEpoch(series({ "train/loss": [[1, 1]] }))).toBeNull();
  });
});

describe("sysGauges", () => {
  it("reads the latest value of each system series", () => {
    const m = series({
      "sys/lr": [[1, 0.01], [2, 0.009], [3, 0.008]],
      "sys/grad_norm": [[1, 1.2], [2, 0.9]],
      "sys/throughput": [[1, 120], [2, 140]],
    });
    expect(sysGauges(m)).toEqual({
      lr: 0.008,
      gradNorm: 0.9,
      throughput: 140,
      gpuMemoryMb: null,
    });
  });

  it("is all null for a run with no system telemetry yet", () => {
    expect(sysGauges(new Map())).toEqual({
      lr: null,
      gradNorm: null,
      throughput: null,
      gpuMemoryMb: null,
    });
  });

  it("picks the highest-numbered epoch, not insertion order", () => {
    const m = series({ "sys/lr": [[3, 0.005], [1, 0.01], [2, 0.008]] });
    expect(sysGauges(m).lr).toBe(0.005);
  });
});
