"use client";

import { Card } from "@/components/ui";
import {
  formatDuration,
  type BestEpoch,
  type LiveProgress,
  type RunProgress,
  type SysGauges,
} from "@/lib/training-progress";

const BAR_TONE: Record<string, string> = {
  succeeded: "bg-success",
  failed: "bg-danger",
  stopped: "bg-warning",
  paused: "bg-warning",
};

/** Epoch progress, elapsed time, ETA and the best checkpoint so far
 * (docs/07-ui-ux-spec.md §4.4). Everything is derived from the epoch-level
 * metrics already streamed to the run page. */
export function RunProgressCard({
  progress,
  best,
  status,
  sys,
  live,
}: {
  progress: RunProgress;
  best: BestEpoch | null;
  status: string;
  sys?: SysGauges;
  live?: LiveProgress | null;
}) {
  // A late event for an epoch whose metrics are already in says nothing new.
  const current = live && status === "running" && live.epoch > progress.done ? live : null;
  // Nothing to show for a run that hasn't produced an epoch and has no plan.
  if (progress.done === 0 && progress.total === null && !current) return null;

  const percent = progress.fraction === null ? null : Math.round(progress.fraction * 100);
  return (
    <Card className="p-4">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-sm font-medium text-fg">
          Epoch {progress.done}
          {progress.total !== null && <span className="text-fg-muted"> / {progress.total}</span>}
        </span>
        <span className="flex gap-3 text-xs text-fg-muted">
          {progress.elapsedSeconds !== null && <span>elapsed {formatDuration(progress.elapsedSeconds)}</span>}
          {progress.etaSeconds !== null && (
            <span className="text-fg-secondary">~{formatDuration(progress.etaSeconds)} left</span>
          )}
        </span>
      </div>

      {percent !== null && (
        <div
          role="progressbar"
          aria-label="Training progress"
          aria-valuemin={0}
          aria-valuemax={progress.total ?? undefined}
          aria-valuenow={Math.min(progress.done, progress.total ?? progress.done)}
          aria-valuetext={`${percent}% — epoch ${progress.done} of ${progress.total}`}
          className="h-2 overflow-hidden rounded-full bg-white/8"
        >
          <div
            className={`h-full rounded-full transition-[width] duration-500 ${BAR_TONE[status] ?? "bg-primary"}`}
            style={{ width: `${percent}%` }}
          />
        </div>
      )}

      {current && (
        <p className="mt-2 flex flex-wrap gap-x-3 font-mono text-xs text-fg-secondary">
          <span>
            epoch {current.epoch}: step {current.step} / {current.steps}
          </span>
          {current.loss !== null && <span>loss {current.loss.toFixed(4)}</span>}
          <span>{current.samples_per_second.toFixed(1)} samples/s</span>
          <span>~{formatDuration(current.eta_seconds)} left in epoch</span>
          {current.gpu_utilization !== undefined && <span>GPU {current.gpu_utilization}%</span>}
        </p>
      )}

      {best && (
        <p className="mt-3 text-xs text-fg-secondary">
          Best checkpoint:{" "}
          <span className="font-mono text-fg">
            {best.series} {best.value.toFixed(4)}
          </span>{" "}
          at epoch {best.epoch}
          {best.epoch !== progress.done && (
            <span className="text-fg-muted"> · latest {best.latest.toFixed(4)}</span>
          )}
        </p>
      )}

      {sys && (sys.lr !== null || sys.gradNorm !== null || sys.throughput !== null || sys.gpuMemoryMb !== null) && (
        <dl className="mt-3 flex flex-wrap gap-x-5 gap-y-1 border-t border-white/8 pt-3 text-xs">
          {sys.lr !== null && <SysGauge label="LR" value={sys.lr.toExponential(2)} />}
          {sys.gradNorm !== null && <SysGauge label="Grad norm" value={sys.gradNorm.toFixed(4)} />}
          {sys.throughput !== null && (
            <SysGauge label="Throughput" value={`${sys.throughput.toFixed(1)}/s`} />
          )}
          {sys.gpuMemoryMb !== null && (
            <SysGauge label="GPU mem" value={`${sys.gpuMemoryMb.toFixed(0)} MB`} />
          )}
        </dl>
      )}
    </Card>
  );
}

function SysGauge({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <dt className="text-fg-muted">{label}</dt>
      <dd className="font-mono text-fg-secondary">{value}</dd>
    </div>
  );
}
