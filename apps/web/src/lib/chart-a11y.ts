/** Accessible descriptions of line charts (NFR-5): a spoken summary and an
 * aligned data table, so the numbers aren't locked inside an SVG. */

export type ChartSeries = { label: string; points: readonly (readonly [number, number])[] };

export type SeriesStats = {
  label: string;
  count: number;
  first: number;
  last: number;
  min: number;
  max: number;
  /** x (step) at which the minimum / maximum occurred. */
  minAt: number;
  maxAt: number;
};

/** Stats per non-empty series; series with no points are skipped. */
export function seriesStats(series: readonly ChartSeries[]): SeriesStats[] {
  const out: SeriesStats[] = [];
  for (const s of series) {
    if (s.points.length === 0) continue;
    let min = s.points[0];
    let max = s.points[0];
    for (const p of s.points) {
      if (p[1] < min[1]) min = p;
      if (p[1] > max[1]) max = p;
    }
    out.push({
      label: s.label,
      count: s.points.length,
      first: s.points[0][1],
      last: s.points[s.points.length - 1][1],
      min: min[1],
      max: max[1],
      minAt: min[0],
      maxAt: max[0],
    });
  }
  return out;
}

/** One sentence per series, e.g. "train/loss: 5 points, from 0.9 to 0.21; lowest 0.21 at step 4." */
export function chartSummary(
  series: readonly ChartSeries[],
  fmt: (v: number) => string = (v) => v.toPrecision(3),
  xFmt: (x: number) => string = (x) => `step ${x}`,
): string {
  const stats = seriesStats(series);
  if (stats.length === 0) return "No data yet.";
  return stats
    .map((s) => {
      const points = `${s.count} point${s.count === 1 ? "" : "s"}`;
      if (s.count === 1) return `${s.label}: ${points}, value ${fmt(s.last)}.`;
      return `${s.label}: ${points}, from ${fmt(s.first)} to ${fmt(s.last)}; lowest ${fmt(s.min)} at ${xFmt(s.minAt)}, highest ${fmt(s.max)} at ${xFmt(s.maxAt)}.`;
    })
    .join(" ");
}

export type TableModel = { columns: string[]; rows: { x: number; values: (number | null)[] }[]; truncated: number };

/** Union of x values across series, ascending, with a null where a series has no
 * point. Only the most recent `maxRows` rows are kept so a long run can't create
 * a huge DOM table; `truncated` reports how many earlier rows were dropped. */
export function chartTable(series: readonly ChartSeries[], maxRows = 200): TableModel {
  const columns = series.map((s) => s.label);
  const byX = new Map<number, (number | null)[]>();
  series.forEach((s, i) => {
    for (const [x, y] of s.points) {
      const row = byX.get(x) ?? Array.from({ length: series.length }, () => null);
      row[i] = y;
      byX.set(x, row);
    }
  });
  const all = [...byX.entries()].sort((a, b) => a[0] - b[0]).map(([x, values]) => ({ x, values }));
  const truncated = Math.max(0, all.length - maxRows);
  return { columns, rows: truncated ? all.slice(truncated) : all, truncated };
}
