"use client";

/** Lightweight SVG line chart for epoch-level training curves.
 *  (uPlot arrives with high-frequency step metrics per the UI/UX spec.) */

const SERIES_COLORS = ["#7C5CFF", "#22D3EE", "#34D399", "#FBBF24", "#F87171"];

export type Series = { label: string; points: [number, number][] };

export function LineChart({
  series,
  height = 180,
  valueFormat = (v: number) => v.toPrecision(3),
}: {
  series: Series[];
  height?: number;
  valueFormat?: (v: number) => string;
}) {
  const all = series.flatMap((s) => s.points);
  if (all.length === 0) {
    return (
      <div
        className="flex items-center justify-center text-xs text-fg-muted"
        style={{ height }}
      >
        waiting for data…
      </div>
    );
  }
  const xs = all.map((p) => p[0]);
  const ys = all.map((p) => p[1]);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMin = Math.min(...ys);
  const yMax = Math.max(...ys);
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const width = 560;
  const pad = 8;

  const toX = (x: number) => pad + ((x - xMin) / xSpan) * (width - 2 * pad);
  const toY = (y: number) => height - pad - ((y - yMin) / ySpan) * (height - 2 * pad);

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label="training metric chart"
      >
        {series.map((s, i) => (
          <polyline
            key={s.label}
            fill="none"
            stroke={SERIES_COLORS[i % SERIES_COLORS.length]}
            strokeWidth={2}
            strokeLinejoin="round"
            points={s.points.map((p) => `${toX(p[0])},${toY(p[1])}`).join(" ")}
          />
        ))}
        {series.map((s, i) =>
          s.points.map((p) => (
            <circle
              key={`${s.label}-${p[0]}`}
              cx={toX(p[0])}
              cy={toY(p[1])}
              r={2.5}
              fill={SERIES_COLORS[i % SERIES_COLORS.length]}
            />
          )),
        )}
      </svg>
      <div className="mt-1 flex items-center justify-between">
        <div className="flex gap-4">
          {series.map((s, i) => (
            <span key={s.label} className="flex items-center gap-1.5 text-xs text-fg-secondary">
              <span
                className="inline-block size-2 rounded-full"
                style={{ background: SERIES_COLORS[i % SERIES_COLORS.length] }}
              />
              {s.label}
            </span>
          ))}
        </div>
        <span className="text-[10px] text-fg-muted">
          {valueFormat(yMin)} – {valueFormat(yMax)}
        </span>
      </div>
    </div>
  );
}
