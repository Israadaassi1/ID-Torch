/** Progress, ETA and best epoch for a training run (docs/07-ui-ux-spec.md §4.4),
 * derived from the epoch-level metrics the trainer already emits: one point per
 * epoch per series, keyed "split/name" (e.g. "val/accuracy"), plus
 * "sys/epoch_seconds" — the duration of that single epoch. */

/** step (epoch) → value, per "split/name" series. */
export type MergedSeries = Map<string, Map<number, number>>;

export type RunStatus = string;

export type RunProgress = {
  /** Epochs finished so far (highest epoch seen in any series). */
  done: number;
  /** Planned epochs from the run config, if known. */
  total: number | null;
  /** 0..1, or null when the total is unknown. */
  fraction: number | null;
  /** Wall-clock time spent in finished epochs. */
  elapsedSeconds: number | null;
  /** Estimated time left; null unless the run is active and we have a pace. */
  etaSeconds: number | null;
};

const ACTIVE = new Set(["running", "starting"]);
/** ETA uses the most recent epochs, so it tracks a run that speeds up or slows down. */
const PACE_WINDOW = 3;

export function runProgress(
  merged: MergedSeries,
  totalEpochs: unknown,
  status: RunStatus,
): RunProgress {
  let done = 0;
  for (const series of merged.values()) for (const step of series.keys()) done = Math.max(done, step);

  const total =
    typeof totalEpochs === "number" && Number.isFinite(totalEpochs) && totalEpochs > 0
      ? Math.floor(totalEpochs)
      : null;

  const seconds = [...(merged.get("sys/epoch_seconds")?.entries() ?? [])]
    .sort((a, b) => a[0] - b[0])
    .map(([, v]) => v);
  const elapsedSeconds = seconds.length ? seconds.reduce((a, b) => a + b, 0) : null;
  const recent = seconds.slice(-PACE_WINDOW);
  const pace = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : null;

  const etaSeconds =
    ACTIVE.has(status) && total !== null && pace !== null && total > done ? (total - done) * pace : null;

  return {
    done,
    total,
    fraction: total === null ? null : Math.min(1, done / total),
    elapsedSeconds,
    etaSeconds,
  };
}

/** "38s", "4m 05s", "1h 05m". */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
}

/** Latest value of a "sys/*" series, e.g. throughput or LR — undefined/empty
 * series (a run that hasn't emitted it, or hasn't started) is null, not 0,
 * so the UI can tell "no data yet" from "a genuine zero reading" apart. */
function latestSysValue(merged: MergedSeries, name: string): number | null {
  const series = merged.get(`sys/${name}`);
  if (!series || series.size === 0) return null;
  const steps = [...series.keys()].sort((a, b) => a - b);
  return series.get(steps[steps.length - 1]) ?? null;
}

export type SysGauges = {
  lr: number | null;
  gradNorm: number | null;
  throughput: number | null;
  gpuMemoryMb: number | null;
};

/** R2.1: the per-epoch system telemetry the trainer emits alongside loss —
 * learning rate, gradient norm, samples/sec, and (GPU runs only) peak
 * memory — rendered as small gauges next to the progress bar. */
export function sysGauges(merged: MergedSeries): SysGauges {
  return {
    lr: latestSysValue(merged, "lr"),
    gradNorm: latestSysValue(merged, "grad_norm"),
    throughput: latestSysValue(merged, "throughput"),
    gpuMemoryMb: latestSysValue(merged, "gpu_memory_mb"),
  };
}

/** The latest `run.progress` event: where the trainer is inside an epoch.
 * Live only, never stored, so a reloaded page has none until the next one. */
export type LiveProgress = {
  epoch: number;
  step: number;
  steps: number;
  loss: number | null;
  samples_per_second: number;
  /** Left in this epoch, not in the run. */
  eta_seconds: number;
  /** Percent; absent without a GPU or the library that reads it. */
  gpu_utilization?: number;
};

export type BestEpoch = { series: string; epoch: number; value: number; latest: number };

/** Lower is better for losses and errors, higher for everything else. */
export const isLowerBetter = (name: string) => /loss|mse|mae|rmse|error/i.test(name);

/** The epoch at which the run's headline validation metric was best, so the UI
 * can say "best val/accuracy 0.93 at epoch 3". `metricName` is the run's
 * `best_metric.name`; it may or may not carry the "val/" prefix. Falls back to
 * validation loss when the named series isn't available. */
export function bestEpoch(merged: MergedSeries, metricName?: string | null): BestEpoch | null {
  const candidates = [
    metricName ?? "",
    // best_metric says "val_miou" where the series is "val/miou".
    metricName ? `val/${metricName.replace(/^val_/, "")}` : "",
    "val/accuracy",
    "val/mse",
    "val/loss",
  ].filter(Boolean);
  const key = candidates.find((k) => (merged.get(k)?.size ?? 0) > 0);
  if (!key) return null;

  const points = [...merged.get(key)!.entries()].sort((a, b) => a[0] - b[0]);
  const lower = isLowerBetter(key);
  let best = points[0];
  for (const p of points) if (lower ? p[1] < best[1] : p[1] > best[1]) best = p;
  return { series: key, epoch: best[0], value: best[1], latest: points[points.length - 1][1] };
}
