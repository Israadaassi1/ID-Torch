/** Hyperparameter-study analysis for the Tune page (FR-10.3): the geometry of a
 * parallel-coordinates plot and an estimate of which parameters matter. Pure
 * functions over the trials the API already returns. */

export type Trial = {
  number: number;
  params: Record<string, unknown>;
  value: number | null;
  state: string;
};

export type Direction = "minimize" | "maximize";

export const directionOf = (objective: Record<string, unknown> | undefined): Direction =>
  objective?.direction === "minimize" ? "minimize" : "maximize";

export type Axis = {
  name: string;
  kind: "numeric" | "categorical";
  /** Numeric axes spanning several orders of magnitude (learning rates) are drawn on a log scale. */
  log: boolean;
  min: number;
  max: number;
  /** Categorical axes: the values, alphabetical. */
  categories: string[];
};

const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** Trials that have an objective value (pruned or failed ones may not). */
export const scored = (trials: readonly Trial[]): (Trial & { value: number })[] =>
  trials.filter((t): t is Trial & { value: number } => isNumber(t.value));

export function buildAxes(trials: readonly Trial[]): Axis[] {
  const names: string[] = [];
  for (const t of trials) for (const k of Object.keys(t.params)) if (!names.includes(k)) names.push(k);

  return names.map((name) => {
    const values = trials.map((t) => t.params[name]).filter((v) => v !== undefined && v !== null);
    if (values.length > 0 && values.every(isNumber)) {
      const min = Math.min(...values);
      const max = Math.max(...values);
      return { name, kind: "numeric", log: min > 0 && max / min >= 100, min, max, categories: [] };
    }
    const categories = [...new Set(values.map(String))].sort((a, b) => a.localeCompare(b));
    return { name, kind: "categorical", log: false, min: 0, max: Math.max(categories.length - 1, 0), categories };
  });
}

/** Where `raw` sits on the axis, 0 (bottom) to 1 (top); null when the trial has no such parameter. */
export function axisPosition(axis: Axis, raw: unknown): number | null {
  if (raw === undefined || raw === null) return null;
  if (axis.kind === "categorical") {
    const i = axis.categories.indexOf(String(raw));
    if (i < 0) return null;
    return axis.categories.length <= 1 ? 0.5 : i / (axis.categories.length - 1);
  }
  if (!isNumber(raw)) return null;
  if (axis.max === axis.min) return 0.5;
  if (axis.log) {
    const [lo, hi] = [Math.log10(axis.min), Math.log10(axis.max)];
    return (Math.log10(raw) - lo) / (hi - lo);
  }
  return (raw - axis.min) / (axis.max - axis.min);
}

export type ParallelLine = {
  number: number;
  value: number;
  /** 0 (worst) to 1 (best), for colouring. */
  quality: number;
  /** One position per axis, in axis order. */
  positions: (number | null)[];
  /** Objective axis position with "better" at the top. */
  objective: number;
  isBest: boolean;
};

export type ParallelModel = {
  axes: Axis[];
  lines: ParallelLine[];
  /** Trials left out because they have no objective value. */
  hidden: number;
  objectiveMin: number;
  objectiveMax: number;
  direction: Direction;
};

export function parallelModel(trials: readonly Trial[], direction: Direction): ParallelModel {
  const withValue = scored(trials);
  const axes = buildAxes(withValue);
  const values = withValue.map((t) => t.value);
  const objectiveMin = values.length ? Math.min(...values) : 0;
  const objectiveMax = values.length ? Math.max(...values) : 0;
  const span = objectiveMax - objectiveMin;
  // A pruned trial's value is where it was cut off, not a result.
  const finals = withValue.filter((t) => t.state !== "pruned").map((t) => t.value);
  const bestValue = direction === "minimize" ? Math.min(...finals) : Math.max(...finals);

  const lines = withValue.map((t): ParallelLine => {
    const raw = span === 0 ? 0.5 : (t.value - objectiveMin) / span;
    const quality = span === 0 ? 1 : direction === "minimize" ? 1 - raw : raw;
    return {
      number: t.number,
      value: t.value,
      quality,
      positions: axes.map((a) => axisPosition(a, t.params[a.name])),
      objective: quality,
      isBest: t.state !== "pruned" && t.value === bestValue,
    };
  });

  return { axes, lines, hidden: trials.length - withValue.length, objectiveMin, objectiveMax, direction };
}

/** Average ranks (ties share the mean rank), 1-based. */
function ranks(values: readonly number[]): number[] {
  const order = values.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
  const out = new Array<number>(values.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    const rank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) out[order[k][1]] = rank;
    i = j + 1;
  }
  return out;
}

function pearson(a: readonly number[], b: readonly number[]): number {
  const n = a.length;
  const ma = a.reduce((s, v) => s + v, 0) / n;
  const mb = b.reduce((s, v) => s + v, 0) / n;
  let cov = 0;
  let va = 0;
  let vb = 0;
  for (let i = 0; i < n; i++) {
    cov += (a[i] - ma) * (b[i] - mb);
    va += (a[i] - ma) ** 2;
    vb += (b[i] - mb) ** 2;
  }
  return va === 0 || vb === 0 ? 0 : cov / Math.sqrt(va * vb);
}

export type Influence = { name: string; influence: number; kind: "numeric" | "categorical" };

/** Fewer completed trials than this and any "importance" is noise. */
export const MIN_TRIALS_FOR_INFLUENCE = 6;

/** A rough ranking of how strongly each parameter moves the objective, 0..1:
 * |Spearman rank correlation| for numeric parameters, the correlation ratio (η)
 * for categorical ones. It is an estimate from the trials at hand — it cannot
 * see interactions — and is not Optuna's fANOVA. */
export function paramInfluence(trials: readonly Trial[]): Influence[] {
  const done = scored(trials);
  if (done.length < MIN_TRIALS_FOR_INFLUENCE) return [];
  const objective = done.map((t) => t.value);
  const objectiveRanks = ranks(objective);
  const mean = objective.reduce((s, v) => s + v, 0) / objective.length;
  const totalSS = objective.reduce((s, v) => s + (v - mean) ** 2, 0);

  return buildAxes(done)
    .map((axis): Influence | null => {
      // Only trials that actually set this parameter take part.
      const rows = done
        .map((t, i) => ({ raw: t.params[axis.name], i }))
        .filter((r) => r.raw !== undefined && r.raw !== null);
      if (rows.length < MIN_TRIALS_FOR_INFLUENCE) return null;

      if (axis.kind === "numeric") {
        const xs = rows.map((r) => r.raw as number);
        const rho = Math.abs(pearson(ranks(xs), rows.map((r) => objectiveRanks[r.i])));
        return { name: axis.name, influence: rho, kind: "numeric" };
      }

      const groups = new Map<string, number[]>();
      for (const r of rows) {
        const key = String(r.raw);
        groups.set(key, [...(groups.get(key) ?? []), objective[r.i]]);
      }
      const ys = rows.map((r) => objective[r.i]);
      const my = ys.reduce((s, v) => s + v, 0) / ys.length;
      const between = [...groups.values()].reduce((s, g) => {
        const mg = g.reduce((a, b) => a + b, 0) / g.length;
        return s + g.length * (mg - my) ** 2;
      }, 0);
      const total = ys.reduce((s, v) => s + (v - my) ** 2, 0) || totalSS;
      return { name: axis.name, influence: total === 0 ? 0 : Math.sqrt(Math.min(1, between / total)), kind: "categorical" };
    })
    .filter((x): x is Influence => x !== null)
    .sort((a, b) => b.influence - a.influence);
}

/** "0.0031" or "1.2e-5" — compact axis labels that stay readable on a log scale. */
export function formatAxisValue(v: number): string {
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs >= 1e4 || abs < 1e-3) return v.toExponential(1);
  return String(Number(v.toPrecision(3)));
}
