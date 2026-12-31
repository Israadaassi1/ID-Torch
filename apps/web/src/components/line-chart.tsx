"use client";

import { useId } from "react";

import { ErrorText } from "@/components/ui";
import { chartSummary, chartTable } from "@/lib/chart-a11y";
import { useSvgPngExport } from "@/lib/use-chart-export";

/** Lightweight SVG line chart for epoch-level training curves.
 *  (uPlot arrives with high-frequency step metrics per the UI/UX spec.)
 *  Every chart carries a text summary and a data-table fallback (NFR-5). */

export const SERIES_COLORS = ["#7C5CFF", "#22D3EE", "#34D399", "#FBBF24", "#F87171"];

export type Series = { label: string; points: [number, number][] };

export function LineChart({
  series,
  title = "training metric chart",
  height = 180,
  valueFormat = (v: number) => v.toPrecision(3),
  xFormat,
  xLabel = "step",
}: {
  series: Series[];
  title?: string;
  height?: number;
  valueFormat?: (v: number) => string;
  /** Formats the x axis wherever it is spoken or tabulated. Training curves
   *  leave it unset and keep reading as "step 4"; a chart whose x is a
   *  timestamp passes a date formatter so the accessible fallback shows dates
   *  rather than epoch milliseconds. */
  xFormat?: (x: number) => string;
  xLabel?: string;
}) {
  const summaryId = useId();
  // Width is fixed below; height is a prop, so the export matches whatever
  // this instance actually renders rather than a hardcoded box.
  const { svgRef, exportError, exportPng } = useSvgPngExport(title, 560, height);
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
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label={title}
        aria-describedby={summaryId}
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
      <p id={summaryId} className="sr-only">
        {chartSummary(series, valueFormat, xFormat)}
      </p>
      <div className="mt-1 flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
        <div className="gap-x-4 gap-y-1" style={{ display: "flex", flexWrap: "wrap", columnGap: 16 }}>
          {series.map((s, i) => (
            <span
              key={s.label}
              className="text-xs text-fg-secondary"
              style={{ display: "flex", alignItems: "center", gap: 6 }}
            >
              <span
                className="rounded-full"
                style={{
                  // Sized and coloured inline too: the printed report has no stylesheet.
                  display: "inline-block",
                  width: 8,
                  height: 8,
                  printColorAdjust: "exact",
                  background: SERIES_COLORS[i % SERIES_COLORS.length],
                }}
              />
              {s.label}
            </span>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="text-[10px] text-fg-muted">
            {valueFormat(yMin)} – {valueFormat(yMax)}
          </span>
          <button
            type="button"
            data-doc-ui
            onClick={() => void exportPng()}
            className="text-[10px] text-fg-muted hover:text-fg-secondary"
          >
            Download PNG
          </button>
        </div>
      </div>
      <ErrorText>{exportError}</ErrorText>
      <DataTable
        series={series}
        title={title}
        valueFormat={valueFormat}
        xFormat={xFormat}
        xLabel={xLabel}
      />
    </div>
  );
}

function DataTable({
  series,
  title,
  valueFormat,
  xFormat,
  xLabel,
}: {
  series: Series[];
  title: string;
  valueFormat: (v: number) => string;
  xFormat?: (x: number) => string;
  xLabel: string;
}) {
  const table = chartTable(series);
  return (
    <details data-doc-ui className="mt-2 text-xs text-fg-muted">
      <summary className="cursor-pointer select-none hover:text-fg-secondary">
        View data as table
      </summary>
      <div className="mt-2 max-h-40 overflow-auto rounded-lg border border-white/8">
        <table className="w-full text-left">
          <caption className="sr-only">{title}</caption>
          <thead className="sticky top-0 bg-surface text-fg-muted">
            <tr>
              <th scope="col" className="px-2 py-1 font-medium">
                {xLabel}
              </th>
              {table.columns.map((c) => (
                <th key={c} scope="col" className="px-2 py-1 font-medium">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono text-fg-secondary">
            {table.rows.map((row) => (
              <tr key={row.x} className="border-t border-white/5">
                <th scope="row" className="px-2 py-1 font-normal text-fg-muted">
                  {xFormat ? xFormat(row.x) : row.x}
                </th>
                {row.values.map((v, i) => (
                  <td key={table.columns[i]} className="px-2 py-1">
                    {v === null ? "—" : valueFormat(v)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {table.truncated > 0 && (
        <p className="mt-1">Showing the latest {table.rows.length} steps; {table.truncated} earlier hidden.</p>
      )}
    </details>
  );
}
