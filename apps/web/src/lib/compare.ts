/** Run comparison helpers (FR-8.2): metric rows with deltas, and overlaid curves. */

import { isLowerBetter } from "./training-progress";

export type MetricSeries = { split: string; name: string; points: [number, number][] };
export type MetricsByRun = Record<string, MetricSeries[]>;

/** Curves worth overlaying, in display order. */
export const CHART_KEYS = [
  "train/loss",
  "val/loss",
  "val/accuracy",
  "val/mse",
  "val/miou",
  "val/pixel_accuracy",
  "val/map50",
  "val/token_accuracy",
  "val/exact_match",
] as const;

/** The overlay charts that at least one compared run has data for. */
export function chartKeys(byRun: MetricsByRun): string[] {
  const present = new Set<string>();
  for (const series of Object.values(byRun)) {
    for (const s of series) if (s.points.length > 0) present.add(`${s.split}/${s.name}`);
  }
  return CHART_KEYS.filter((k) => present.has(k));
}

export type OverlaySeries = { label: string; points: [number, number][] };

/** One series per compared run for `key`, in run order. Runs without that
 * metric get an empty series rather than being dropped, so a run keeps the same
 * color in every chart and matches its column in the tables. */
export function overlaySeries(
  byRun: MetricsByRun,
  names: Record<string, string>,
  runIds: readonly string[],
  key: string,
): OverlaySeries[] {
  return runIds.map((id) => {
    const found = (byRun[id] ?? []).find((s) => `${s.split}/${s.name}` === key);
    return {
      label: names[id] ?? id.slice(0, 8),
      points: found ? [...found.points].sort((a, b) => a[0] - b[0]) : [],
    };
  });
}

export type MetricRow = {
  key: string;
  finals: (number | null)[];
  /** Index (into runIds) of the best final value, or null when fewer than two runs have one. */
  bestIndex: number | null;
  /** Each run's final value minus the first run's; null for the first run or a missing value. */
  deltas: (number | null)[];
};

/** Table rows for the final-metrics comparison. The first run is the baseline. */
export function metricRows(
  deltas: readonly { key: string; finals: Record<string, number> }[],
  runIds: readonly string[],
): MetricRow[] {
  return deltas.map(({ key, finals }) => {
    const values = runIds.map((id) => (typeof finals[id] === "number" ? finals[id] : null));
    const present = values.filter((v): v is number => v !== null);
    let bestIndex: number | null = null;
    if (present.length >= 2) {
      const target = isLowerBetter(key) ? Math.min(...present) : Math.max(...present);
      bestIndex = values.findIndex((v) => v === target);
    }
    const base = values[0];
    return {
      key,
      finals: values,
      bestIndex,
      deltas: values.map((v, i) => (i === 0 || v === null || base === null ? null : v - base)),
    };
  });
}

/** "+0.0310" / "−0.0120" (real minus sign); tiny differences read as "±0". */
export function formatDelta(delta: number, digits = 4): string {
  if (Math.abs(delta) < 10 ** -digits / 2) return "±0";
  return `${delta > 0 ? "+" : "−"}${Math.abs(delta).toFixed(digits)}`;
}

/** Whether a delta moved the metric the right way: "better", "worse" or "same". */
export function deltaVerdict(key: string, delta: number): "better" | "worse" | "same" {
  if (Math.abs(delta) < 1e-9) return "same";
  return (delta < 0) === isLowerBetter(key) ? "better" : "worse";
}
