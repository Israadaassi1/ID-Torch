"use client";

import {
  MIN_TRIALS_FOR_INFLUENCE,
  formatAxisValue,
  paramInfluence,
  parallelModel,
  scored,
  type Axis,
  type Direction,
  type ParallelLine,
  type Trial,
} from "@/lib/hpo";

const W = 620;
const H = 250;
const PAD = { left: 48, right: 48, top: 40, bottom: 26 };
const BEST_COLOR = "#FBBF24";

const axisX = (i: number, n: number) =>
  n <= 1 ? W / 2 : PAD.left + (i * (W - PAD.left - PAD.right)) / (n - 1);
const posY = (pos: number) => PAD.top + (1 - pos) * (H - PAD.top - PAD.bottom);

/** Break a line wherever a trial has no value for a parameter, instead of
 * drawing a misleading segment across the gap. */
function segments(line: ParallelLine, n: number): string[] {
  const points = [...line.positions, line.objective];
  const out: string[] = [];
  let current: string[] = [];
  points.forEach((pos, i) => {
    if (pos === null) {
      if (current.length > 1) out.push(current.join(" "));
      current = [];
    } else {
      current.push(`${axisX(i, n)},${posY(pos)}`);
    }
  });
  if (current.length > 1) out.push(current.join(" "));
  return out;
}

function axisTicks(axis: Axis): { top: string; bottom: string } {
  if (axis.kind === "categorical") {
    const last = axis.categories.length - 1;
    return { top: axis.categories[last] ?? "", bottom: last > 0 ? axis.categories[0] : "" };
  }
  return { top: formatAxisValue(axis.max), bottom: axis.max === axis.min ? "" : formatAxisValue(axis.min) };
}

const truncate = (s: string, n = 12) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

/** Parallel coordinates (FR-10.3): every trial is a line across the parameter
 * axes and ends at the objective, whose axis puts "better" at the top. Good
 * trials are drawn last and brighter; the best trial is highlighted. */
export function ParallelCoordinates({ trials, direction }: { trials: Trial[]; direction: Direction }) {
  const model = parallelModel(trials, direction);
  const n = model.axes.length + 1; // + objective
  const byNumber = new Map(trials.map((t) => [t.number, t]));
  const best = model.lines.find((l) => l.isBest);
  const drawOrder = [...model.lines].sort((a, b) => a.quality - b.quality);

  const describe = (l: ParallelLine) => {
    const params = Object.entries(byNumber.get(l.number)?.params ?? {})
      .map(([k, v]) => `${k}=${typeof v === "number" ? formatAxisValue(v) : String(v)}`)
      .join(", ");
    return `Trial ${l.number}: objective ${l.value.toFixed(4)}${params ? ` (${params})` : ""}`;
  };

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="w-full"
      role="img"
      aria-label={`Parallel coordinates of ${model.lines.length} trials across ${model.axes.length} parameters and the objective.${
        best ? ` ${describe(best)} is best.` : ""
      } The trial table below has the same numbers.`}
    >
      {model.axes.map((axis, i) => {
        const ticks = axisTicks(axis);
        return (
          <g key={axis.name}>
            <line x1={axisX(i, n)} x2={axisX(i, n)} y1={PAD.top} y2={H - PAD.bottom} stroke="rgba(255,255,255,0.25)" />
            <text x={axisX(i, n)} y={PAD.top - 18} textAnchor="middle" className="fill-fg-secondary text-[10px] font-medium">
              {truncate(axis.name)}
              {axis.log ? " (log)" : ""}
            </text>
            <text x={axisX(i, n)} y={PAD.top - 6} textAnchor="middle" className="fill-fg-muted font-mono text-[9px]">
              {truncate(ticks.top, 9)}
            </text>
            <text x={axisX(i, n)} y={H - PAD.bottom + 12} textAnchor="middle" className="fill-fg-muted font-mono text-[9px]">
              {truncate(ticks.bottom, 9)}
            </text>
          </g>
        );
      })}

      <g>
        <line x1={axisX(n - 1, n)} x2={axisX(n - 1, n)} y1={PAD.top} y2={H - PAD.bottom} stroke="rgba(255,255,255,0.25)" />
        <text x={axisX(n - 1, n)} y={PAD.top - 18} textAnchor="middle" className="fill-accent text-[10px] font-medium">
          objective ↑
        </text>
        <text x={axisX(n - 1, n)} y={PAD.top - 6} textAnchor="middle" className="fill-fg-muted font-mono text-[9px]">
          {formatAxisValue(direction === "minimize" ? model.objectiveMin : model.objectiveMax)}
        </text>
        <text x={axisX(n - 1, n)} y={H - PAD.bottom + 12} textAnchor="middle" className="fill-fg-muted font-mono text-[9px]">
          {formatAxisValue(direction === "minimize" ? model.objectiveMax : model.objectiveMin)}
        </text>
      </g>

      {drawOrder.map((line) =>
        segments(line, n).map((points, k) => (
          <polyline
            key={`${line.number}-${k}`}
            points={points}
            fill="none"
            stroke={line.isBest ? BEST_COLOR : `hsl(190 80% ${25 + line.quality * 40}%)`}
            strokeOpacity={line.isBest ? 1 : 0.25 + line.quality * 0.6}
            strokeWidth={line.isBest ? 2.5 : 1.25}
            strokeLinejoin="round"
          >
            <title>{describe(line)}</title>
          </polyline>
        )),
      )}
    </svg>
  );
}

/** How strongly each parameter moves the objective, as a labelled estimate. */
export function InfluenceBars({ trials }: { trials: Trial[] }) {
  const influence = paramInfluence(trials);
  const count = scored(trials).length;
  if (influence.length === 0) {
    return (
      <p className="text-xs text-fg-muted">
        Parameter influence needs at least {MIN_TRIALS_FOR_INFLUENCE} completed trials ({count} so far).
      </p>
    );
  }
  return (
    <div>
      <h4 className="mb-1 text-xs font-medium text-fg-secondary">Estimated parameter influence</h4>
      <div className="flex flex-col gap-1">
        {influence.map((p) => (
          <div key={p.name} className="flex items-center gap-2">
            <span className="w-24 shrink-0 truncate font-mono text-[11px] text-fg-secondary">{p.name}</span>
            <div
              role="meter"
              aria-label={`Influence of ${p.name}`}
              aria-valuemin={0}
              aria-valuemax={1}
              aria-valuenow={Number(p.influence.toFixed(2))}
              className="h-2.5 flex-1 overflow-hidden rounded bg-white/5"
            >
              <div className="h-full rounded bg-accent/70" style={{ width: `${Math.max(2, p.influence * 100)}%` }} />
            </div>
            <span className="w-10 shrink-0 text-right font-mono text-[11px] text-accent">{p.influence.toFixed(2)}</span>
          </div>
        ))}
      </div>
      <p className="mt-1 text-[10px] text-fg-muted">
        A rough estimate from {count} trials: rank correlation with the objective for numeric parameters,
        variance explained for categorical ones. It misses interactions between parameters.
      </p>
    </div>
  );
}

/** Study charts shown above the trial table. */
export function HpoCharts({ trials, direction }: { trials: Trial[]; direction: Direction }) {
  const drawn = scored(trials).length;
  if (drawn < 2) return null;
  const hidden = trials.length - drawn;
  return (
    <div className="flex flex-col gap-4">
      <div>
        <h4 className="mb-1 text-xs font-medium text-fg-secondary">Trials across the search space</h4>
        <ParallelCoordinates trials={trials} direction={direction} />
        <p className="text-[10px] text-fg-muted">
          Each line is one trial; brighter is better, gold is the best.
          {hidden > 0 && ` ${hidden} trial${hidden === 1 ? "" : "s"} without a value not drawn.`}
        </p>
      </div>
      <InfluenceBars trials={trials} />
    </div>
  );
}
