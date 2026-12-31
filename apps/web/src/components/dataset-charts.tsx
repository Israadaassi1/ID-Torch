"use client";

import { useQueries } from "@tanstack/react-query";
import { useId, useState, type ReactNode } from "react";
import { flushSync } from "react-dom";

import { LineChart, SERIES_COLORS } from "@/components/line-chart";
import { Card, ErrorText } from "@/components/ui";
import { API_URL, useAuth } from "@/lib/auth-store";
import { useSvgPngExport } from "@/lib/use-chart-export";
import { describeWaveform, waveformPath, type WaveformClip } from "@/lib/waveform";

type GalleryClass = { label: string; samples: { name: string; thumbnail_png: string }[] };

export type ChartManifest = { charts: { key: string; type: string; title: string }[] };

export type ChartPayload = {
  key: string;
  type: string;
  title: string;
  labels?: string[];
  values?: number[];
  bin_edges?: number[];
  counts?: number[];
  matrix?: number[][];
  classes?: GalleryClass[];
  classes_total?: number;
  x_label?: string;
  timestamps?: string[];
  series?: { label: string; values: (number | null)[] }[];
  points_total?: number;
  columns?: string[];
  explained_variance?: number[];
  points?: { x: number; y: number; label: string | null }[];
  rows_total?: number;
  rows_used?: number;
  clips?: WaveformClip[];
  undrawable?: number;
};

/** A version's stored chart payloads, one query each. A definite 4xx means the
 * chart is not there; anything else is retried and never cached as missing.
 * Either way the others still load. */
export function useDatasetCharts(versionId: string, manifest: ChartManifest | null) {
  const keys = manifest?.charts.map((c) => c.key) ?? [];
  const results = useQueries({
    queries: keys.map((key) => ({
      queryKey: ["charts", versionId, key],
      queryFn: async (): Promise<ChartPayload | null> => {
        const token = await useAuth.getState().ensureFreshToken();
        // The API 307-redirects to a presigned storage URL; fetch follows.
        const res = await fetch(
          `${API_URL}/api/v1/dataset-versions/${versionId}/viz/${encodeURIComponent(key)}`,
          { headers: token ? { authorization: `Bearer ${token}` } : {} },
        );
        if (res.ok) return (await res.json()) as ChartPayload;
        // A timeout or rate limit is a 4xx that can succeed next time.
        if (res.status >= 400 && res.status < 500 && res.status !== 408 && res.status !== 429) {
          return null;
        }
        throw new Error(`Chart request failed (${res.status}).`);
      },
    })),
  });
  return {
    isLoading: results.some((r) => r.isLoading),
    charts: results.flatMap((r) => r.data ?? []),
    missing: keys.filter((_, i) => results[i].data === null || results[i].isError),
  };
}

export function ChartsSection({
  versionId,
  manifest,
}: {
  versionId: string;
  manifest: ChartManifest;
}) {
  const charts = useDatasetCharts(versionId, manifest);

  if (!charts.charts.length) return null;

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {charts.charts.map((chart) => (
        <Card
          key={chart.key}
          className={`p-4 ${
            ["heatmap", "gallery", "timeseries", "projection", "waveform"].includes(chart.type)
              ? "lg:col-span-2"
              : ""
          }`}
        >
          <h3 className="mb-3 text-sm font-medium text-fg-secondary">{chart.title}</h3>
          <ChartBody chart={chart} />
        </Card>
      ))}
    </div>
  );
}

export function ChartBody({ chart }: { chart: ChartPayload }) {
  return (
    <>
    {chart.type === "bar" && chart.labels && chart.values && (
      <BarList title={chart.title} labels={chart.labels} values={chart.values} />
    )}
    {chart.type === "histogram" && chart.counts && chart.bin_edges && (
      <Histogram title={chart.title} counts={chart.counts} edges={chart.bin_edges} />
    )}
    {chart.type === "heatmap" && chart.labels && chart.matrix && (
      <Heatmap title={chart.title} labels={chart.labels} matrix={chart.matrix} />
    )}
    {chart.type === "gallery" && chart.classes && (
      <ImageGallery classes={chart.classes} labelsTotal={chart.classes_total} />
    )}
    {chart.type === "waveform" && chart.clips && (
      <Waveforms
          title={chart.title}
          clips={chart.clips}
          undrawable={chart.undrawable ?? 0}
        />
    )}
    {chart.type === "timeseries" && chart.timestamps && chart.series && (
      <TimeSeries
        timestamps={chart.timestamps}
        series={chart.series}
        xLabel={chart.x_label ?? "time"}
        title={chart.title}
        pointsTotal={chart.points_total}
      />
    )}
    {chart.type === "projection" && chart.points && (
      <FeatureProjection
        points={chart.points}
        explainedVariance={chart.explained_variance ?? []}
        columns={chart.columns ?? []}
        rowsTotal={chart.rows_total}
        rowsUsed={chart.rows_used}
      />
    )}
    </>
  );
}

// The report is printed from a bare HTML page with none of the app's CSS, so
// whatever draws data sets its size and colour inline.
const PRINT_EXACT = { printColorAdjust: "exact", WebkitPrintColorAdjust: "exact" } as const;
const ROW = { display: "flex", alignItems: "center", gap: 12 } as const;
const PLAIN_LIST = { listStyle: "none", padding: 0 } as const;

/** By code point, so an emoji is never cut in half. */
function clip(text: string, max: number): string {
  const chars = Array.from(text);
  return chars.length > max ? `${chars.slice(0, max - 1).join("")}…` : text;
}

// The export has no stylesheet: every colour and font below is literal.
const EXPORT_TEXT = { fontFamily: "monospace", fontSize: 11, fill: "#9aa3b2" } as const;

/** "Download PNG" for a chart that is not already one SVG. The drawing exists
 * only while it is being rasterized. */
function PngExport({
  title,
  width,
  height,
  draw,
}: {
  title: string;
  width: number;
  height: number;
  draw: () => ReactNode;
}) {
  const [drawing, setDrawing] = useState(false);
  const { svgRef, exportError, exportPng } = useSvgPngExport(title, width, height);

  async function download() {
    flushSync(() => setDrawing(true));
    await exportPng();
    setDrawing(false);
  }

  return (
    <div data-doc-ui>
      <button
        type="button"
        onClick={() => void download()}
        className="text-[10px] text-fg-muted hover:text-fg-secondary"
      >
        Download PNG
      </button>
      <ErrorText>{exportError}</ErrorText>
      {drawing && (
        <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="hidden" aria-hidden>
          {draw()}
        </svg>
      )}
    </div>
  );
}

const BAR_ROW = 22;
const BAR_COLUMN_W = 560;
// Wraps into columns: a canvas has a maximum side, and an image folder can
// have a thousand classes.
const BARS_PER_COLUMN = 100;

function BarList({
  title,
  labels,
  values,
}: {
  title: string;
  labels: string[];
  values: number[];
}) {
  const max = Math.max(...values, 1);
  const columns = Math.max(1, Math.ceil(labels.length / BARS_PER_COLUMN));
  const draw = () =>
    labels.map((label, i) => {
      const x = Math.floor(i / BARS_PER_COLUMN) * BAR_COLUMN_W;
      const y = (i % BARS_PER_COLUMN) * BAR_ROW + 8;
      const length = (values[i] / max) * 340;
      return (
        <g key={label}>
          <text x={x + 8} y={y + 10} {...EXPORT_TEXT} fill="#f2f4f8">
            {clip(label, 18)}
          </text>
          <rect x={x + 140} y={y + 2} width={length} height={8} rx={4} fill="#22d3ee" />
          <text x={x + 148 + length} y={y + 10} {...EXPORT_TEXT}>
            {values[i]}
          </text>
        </g>
      );
    });
  return (
    <div className="flex flex-col gap-2">
    <ul className="flex flex-col gap-2" style={PLAIN_LIST}>
      {labels.map((label, i) => (
        <li key={label} className="text-sm" style={ROW}>
          <span className="w-24 truncate font-mono text-xs text-fg" style={{ minWidth: 96 }}>
            {label}
          </span>
          <div
            aria-hidden
            className="overflow-hidden rounded-full"
            style={{ ...PRINT_EXACT, flex: 1, height: 8, background: "rgba(127,136,150,0.2)" }}
          >
            <div
              className="rounded-full"
              style={{
                ...PRINT_EXACT,
                height: "100%",
                width: `${(values[i] / max) * 100}%`,
                background: "rgba(34,211,238,0.7)",
              }}
            />
          </div>
          <span className="w-12 text-right text-xs text-fg-muted">{values[i]}</span>
        </li>
      ))}
    </ul>
    <PngExport
      title={title}
      width={BAR_COLUMN_W * columns}
      height={BAR_ROW * Math.min(labels.length, BARS_PER_COLUMN) + 16}
      draw={draw}
    />
    </div>
  );
}

function Histogram({ title, counts, edges }: { title: string; counts: number[]; edges: number[] }) {
  const max = Math.max(...counts, 1);
  const fmt = (n: number) =>
    Math.abs(n) >= 1000 ? n.toExponential(1) : Number(n.toFixed(2)).toString();
  const peak = counts.indexOf(Math.max(...counts));
  const total = counts.reduce((sum, n) => sum + n, 0);
  const summary =
    `${total} values from ${fmt(edges[0])} to ${fmt(edges[edges.length - 1])}; ` +
    `the fullest bin, ${fmt(edges[peak])} to ${fmt(edges[peak + 1])}, holds ${counts[peak]}.`;
  const draw = () => (
    <>
      {counts.map((count, i) => {
        const height = (count / max) * 140;
        const step = 544 / counts.length;
        return (
          <rect
            key={i}
            x={8 + i * step}
            y={150 - height}
            width={step - 2}
            height={height}
            fill="#7c5cff"
          />
        );
      })}
      <text x={8} y={166} {...EXPORT_TEXT}>
        {fmt(edges[0])}
      </text>
      <text x={552} y={166} textAnchor="end" {...EXPORT_TEXT}>
        {fmt(edges[edges.length - 1])}
      </text>
      <text x={8} y={188} {...EXPORT_TEXT} fontSize={10}>
        {summary}
      </text>
    </>
  );
  return (
    <div>
      <div
        role="img"
        aria-label={summary}
        className="gap-0.5"
        style={{ display: "flex", alignItems: "flex-end", height: 96 }}
      >
        {counts.map((count, i) => (
          <div
            key={i}
            title={`${fmt(edges[i])}–${fmt(edges[i + 1])}: ${count}`}
            className="rounded-t"
            style={{
              ...PRINT_EXACT,
              flex: 1,
              height: `${(count / max) * 100}%`,
              background: "rgba(124,92,255,0.6)",
            }}
          />
        ))}
      </div>
      <div
        className="mt-1 text-[10px] text-fg-muted"
        style={{ display: "flex", justifyContent: "space-between" }}
      >
        <span>{fmt(edges[0])}</span>
        <span>{fmt(edges[edges.length - 1])}</span>
      </div>
      <p className="mt-1 text-xs text-fg-muted">{summary}</p>
      <PngExport title={title} width={560} height={200} draw={draw} />
    </div>
  );
}

/** R4.5: a pairwise correlation matrix. Color is a redundant cue, not the
 * only one — every cell also shows its numeric value, so this stays
 * readable without relying on color at all (NFR-5). Positive correlation
 * tints toward primary, negative toward danger; strength sets opacity. */
/** A dataset numeric column plotted against its own time axis. Reuses the
 *  shared LineChart (and with it the PNG export, spoken summary and
 *  data-table fallback) by mapping timestamps to epoch milliseconds for
 *  positioning, passing a date formatter so the accessible fallback reads as
 *  dates rather than epoch integers. */
function TimeSeries({
  timestamps,
  series,
  xLabel,
  title,
  pointsTotal,
}: {
  timestamps: string[];
  series: { label: string; values: (number | null)[] }[];
  xLabel: string;
  title: string;
  pointsTotal?: number;
}) {
  const xs = timestamps.map((t) => new Date(t).getTime());
  const chartSeries = series.map((s) => ({
    label: s.label,
    // A null is a gap, not a zero: drop the point rather than invent one.
    points: s.values
      .map((v, i) => [xs[i], v] as [number, number | null])
      .filter((pt): pt is [number, number] => pt[1] !== null && Number.isFinite(pt[0])),
  }));
  const formatStamp = (x: number) => new Date(x).toISOString().slice(0, 16).replace("T", " ");
  return (
    <div>
      <div className="overflow-x-auto">
        <LineChart series={chartSeries} title={title} xLabel={xLabel} xFormat={formatStamp} />
      </div>
      {pointsTotal !== undefined && pointsTotal > timestamps.length && (
        <p className="mt-1 text-xs text-fg-muted">
          Showing {timestamps.length} of {pointsTotal} rows, evenly sampled across the full
          time span.
        </p>
      )}
    </div>
  );
}

/** 2-D PCA of the dataset own feature space. Deliberately distinct from the
 *  Explain page embedding projection, which projects a trained model
 *  activations: the title says which one this is, and the explained-variance
 *  figures say how much of the data the picture accounts for. */
function FeatureProjection({
  points,
  explainedVariance,
  columns,
  rowsTotal,
  rowsUsed,
}: {
  points: { x: number; y: number; label: string | null }[];
  explainedVariance: number[];
  columns: string[];
  rowsTotal?: number;
  rowsUsed?: number;
}) {
  const labels = [...new Set(points.map((pt) => pt.label).filter((l): l is string => l !== null))];
  const xs = points.map((pt) => pt.x);
  const ys = points.map((pt) => pt.y);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMin = Math.min(...ys);
  const yMax = Math.max(...ys);
  const xSpan = xMax - xMin || 1;
  const ySpan = yMax - yMin || 1;
  const width = 560;
  const height = 280;
  const pad = 12;
  const toX = (x: number) => pad + ((x - xMin) / xSpan) * (width - 2 * pad);
  const toY = (y: number) => height - pad - ((y - yMin) / ySpan) * (height - 2 * pad);
  const variance = explainedVariance.map((v) => `${(v * 100).toFixed(1)}%`);
  // R4.5's last remaining piece: the scatter is SVG like the line charts, so
  // it exports through the same helper.
  const { svgRef, exportError, exportPng } = useSvgPngExport(
    "feature projection",
    width,
    height,
  );

  return (
    <div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label={`PCA projection of ${columns.length} numeric columns, ${points.length} points`}
      >
        {points.map((pt, i) => {
          const index = pt.label === null ? -1 : labels.indexOf(pt.label);
          const fill =
            index < 0 ? "#7f8896" : SERIES_COLORS[index % SERIES_COLORS.length];
          // Shape varies with the class as well as colour, so the classes stay
          // distinguishable without relying on colour alone (NFR-5).
          const shape = index < 0 ? 0 : index % 3;
          const cx = toX(pt.x);
          const cy = toY(pt.y);
          if (shape === 1) {
            return (
              <rect key={i} x={cx - 2.5} y={cy - 2.5} width={5} height={5} fill={fill} opacity={0.75} />
            );
          }
          if (shape === 2) {
            return (
              <polygon
                key={i}
                points={`${cx},${cy - 3} ${cx + 3},${cy + 3} ${cx - 3},${cy + 3}`}
                fill={fill}
                opacity={0.75}
              />
            );
          }
          return <circle key={i} cx={cx} cy={cy} r={2.5} fill={fill} opacity={0.75} />;
        })}
      </svg>
      <div
        className="mt-2 gap-y-1 text-xs text-fg-secondary"
        style={{ display: "flex", flexWrap: "wrap", alignItems: "center", columnGap: 16 }}
      >
        {labels.map((label, i) => (
          <span key={label} style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span
              className="inline-block"
              style={{
                ...PRINT_EXACT,
                width: 8,
                height: 8,
                background: SERIES_COLORS[i % SERIES_COLORS.length],
                borderRadius: i % 3 === 0 ? "9999px" : undefined,
                clipPath: i % 3 === 2 ? "polygon(50% 0, 100% 100%, 0 100%)" : undefined,
              }}
            />
            {label} <span className="text-fg-muted">({SHAPE_NAMES[i % 3]})</span>
          </span>
        ))}
        <button
          type="button"
          data-doc-ui
          onClick={() => void exportPng()}
          className="ml-auto text-[10px] text-fg-muted hover:text-fg-secondary"
        >
          Download PNG
        </button>
      </div>
      <ErrorText>{exportError}</ErrorText>
      {variance.length === 2 && (
        <p className="mt-1 text-xs text-fg-muted">
          Component 1 explains {variance[0]} of the variance, component 2 {variance[1]}, from{" "}
          {columns.length} numeric column{columns.length === 1 ? "" : "s"}
          {rowsUsed !== undefined && rowsTotal !== undefined && rowsUsed < rowsTotal
            ? `, over the ${rowsUsed} of ${rowsTotal} rows with no missing values`
            : ""}
          .
        </p>
      )}
    </div>
  );
}

const SHAPE_NAMES = ["circle", "square", "triangle"];

const CELL_W = 96;
const CELL_H = 92;
const CELLS_PER_ROW = 8;

function ImageGallery({
  classes,
  labelsTotal,
}: {
  classes: GalleryClass[];
  labelsTotal?: number;
}) {
  const filterId = useId();
  const [picked, setPicked] = useState("");
  // Another version's gallery may not have the label picked on this one.
  const label = classes.some((c) => c.label === picked) ? picked : "";
  const shown = label ? classes.filter((c) => c.label === label) : classes;
  const cells = shown.flatMap((entry) =>
    entry.samples.map((sample) => ({ ...sample, label: entry.label })),
  );
  const note = label ? `Filtered to label ${label}.` : null;
  const top = note ? 24 : 0;
  // Wide enough for the note even when one thumbnail is showing.
  const width = Math.max(
    CELL_W * Math.min(CELLS_PER_ROW, Math.max(cells.length, 1)),
    note ? Math.min(560, 16 + 7 * note.length) : 0,
  );
  const height = top + CELL_H * Math.ceil(cells.length / CELLS_PER_ROW);
  const draw = () => (
    <>
      {note && (
        <text x={8} y={16} {...EXPORT_TEXT}>
          {note}
        </text>
      )}
      {cells.map((cell, i) => {
        const x = (i % CELLS_PER_ROW) * CELL_W;
        const y = top + Math.floor(i / CELLS_PER_ROW) * CELL_H;
        return (
          <g key={cell.name}>
            <image
              href={cell.thumbnail_png}
              x={x + (CELL_W - 64) / 2}
              y={y + 6}
              width={64}
              height={64}
            />
            <text x={x + CELL_W / 2} y={y + 84} textAnchor="middle" {...EXPORT_TEXT} fontSize={10}>
              {clip(cell.label, 14)}
            </text>
          </g>
        );
      })}
    </>
  );

  return (
    <div className="flex flex-col gap-4">
      <div data-doc-ui className="flex flex-wrap items-center justify-between gap-2">
        {classes.length > 1 ? (
          <div className="flex items-center gap-2 text-xs text-fg-secondary">
            <label htmlFor={filterId}>Label</label>
            <select
              id={filterId}
              value={label}
              onChange={(e) => setPicked(e.target.value)}
              className="rounded-md border border-white/10 bg-elevated px-2 py-1 text-xs text-fg-secondary"
            >
              <option value="">All labels</option>
              {classes.map((c) => (
                <option key={c.label} value={c.label}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <span />
        )}
        <PngExport title={`sample images ${label}`} width={width} height={height} draw={draw} />
      </div>
      {note && <p className="text-xs text-fg-muted">{note}</p>}
      {labelsTotal !== undefined && (
        <p className="text-xs text-fg-muted">
          Showing {classes.length} of {labelsTotal} labels.
        </p>
      )}
      {shown.map((entry) => (
        <div key={entry.label} className="flex flex-col gap-2">
          <h4 className="font-mono text-xs text-fg-muted">
            {entry.label}{" "}
            <span className="text-fg-muted/70">
              ({entry.samples.length} shown)
            </span>
          </h4>
          <ul style={{ ...PLAIN_LIST, display: "flex", flexWrap: "wrap", gap: 8 }}>
            {entry.samples.map((sample) => (
              <li key={sample.name}>
                {/* Thumbnails are inlined data: URIs from the stored chart,
                    so next/image would have nothing to optimize. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={sample.thumbnail_png}
                  alt={`Sample from class ${entry.label}: ${sample.name}`}
                  title={sample.name}
                  width={64}
                  height={64}
                  style={{ objectFit: "contain" }}
                  className="size-16 rounded border border-white/10 bg-white/5"
                />
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  );
}

const WAVE_W = 240;
const WAVE_H = 48;

/** Sampled clips' envelopes grouped by class (R4.5) — the audio counterpart
 * of ImageGallery. Each picture's description is both the SVG's accessible
 * name and visible caption text, so nothing is conveyed by shape alone. */
function Waveforms({
  title,
  clips,
  undrawable,
}: {
  title: string;
  clips: WaveformClip[];
  undrawable: number;
}) {
  const byClass = new Map<string, WaveformClip[]>();
  for (const clip of clips) byClass.set(clip.label, [...(byClass.get(clip.label) ?? []), clip]);
  const draw = () =>
    [...byClass.values()].flat().map((clipped, i) => (
      <g key={clipped.name} transform={`translate(8 ${8 + i * 92})`}>
        <text y={10} {...EXPORT_TEXT} fill="#f2f4f8">
          {clip(`${clipped.label}: ${clipped.name}`, 80)}
        </text>
        <path
          transform="translate(0 18)"
          d={waveformPath(clipped.peaks, 544, WAVE_H)}
          stroke="#22d3ee"
          strokeWidth={Math.max(1, (544 / Math.max(clipped.peaks.length, 1)) * 0.7)}
          fill="none"
        />
        <text y={80} {...EXPORT_TEXT} fontSize={10}>
          {describeWaveform(clipped)}
        </text>
      </g>
    ));
  return (
    <div className="flex flex-col gap-4">
      <PngExport title={title} width={560} height={clips.length * 92 + 8} draw={draw} />
      {[...byClass.entries()].map(([label, group]) => (
        <div key={label} className="flex flex-col gap-2">
          <h4 className="font-mono text-xs text-fg-muted">
            {label} <span className="text-fg-muted/70">({group.length} shown)</span>
          </h4>
          <ul
            style={{
              ...PLAIN_LIST,
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))",
              gap: 12,
            }}
          >
            {group.map((clip) => {
              const description = describeWaveform(clip);
              return (
                <li key={clip.name} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <svg
                    viewBox={`0 0 ${WAVE_W} ${WAVE_H}`}
                    width="100%"
                    height={WAVE_H}
                    preserveAspectRatio="none"
                    role="img"
                    aria-label={`Waveform of ${clip.name}: ${description}`}
                    className="h-12 w-full rounded border border-white/10 bg-white/5 text-accent"
                  >
                    <line x1={0} x2={WAVE_W} y1={WAVE_H / 2} y2={WAVE_H / 2} className="stroke-white/15" strokeWidth={1} />
                    <path
                      d={waveformPath(clip.peaks, WAVE_W, WAVE_H)}
                      stroke="currentColor"
                      strokeWidth={Math.max(1, (WAVE_W / Math.max(clip.peaks.length, 1)) * 0.7)}
                      fill="none"
                    />
                  </svg>
                  <span className="truncate font-mono text-[11px] text-fg-muted" title={clip.name}>
                    {clip.name}
                  </span>
                  <span className="text-xs text-fg-secondary">{description}</span>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
      {undrawable > 0 && (
        <p className="text-xs text-fg-muted">
          {undrawable} sampled {undrawable === 1 ? "clip isn't" : "clips aren't"} drawn — waveforms are
          shown for PCM WAV only; other formats still contribute the statistics above.
        </p>
      )}
    </div>
  );
}

const HEAT_CELL = 48;
const HEAT_MARGIN = 96; // row names
const HEAT_TOP = 28; // column names

function heatColor(value: number): string {
  const intensity = Math.min(1, Math.abs(value));
  const tone = value >= 0 ? "124,92,255" : "248,113,113";
  return `rgba(${tone},${0.15 + intensity * 0.6})`;
}

function Heatmap({ title, labels, matrix }: { title: string; labels: string[]; matrix: number[][] }) {
  const size = HEAT_MARGIN + HEAT_CELL * labels.length + 8;
  const draw = () =>
    labels.map((label, i) => {
      const at = HEAT_MARGIN + i * HEAT_CELL;
      const down = HEAT_TOP + i * HEAT_CELL;
      return (
        <g key={label}>
          <text x={HEAT_MARGIN - 6} y={down + HEAT_CELL / 2 + 4} textAnchor="end" {...EXPORT_TEXT}>
            {clip(label, 12)}
          </text>
          <text x={at + HEAT_CELL / 2} y={HEAT_TOP - 8} textAnchor="middle" {...EXPORT_TEXT}>
            {clip(label, 6)}
          </text>
          {matrix[i].map((value, j) => (
            <g key={labels[j]}>
              <rect
                x={HEAT_MARGIN + j * HEAT_CELL}
                y={down}
                width={HEAT_CELL - 1}
                height={HEAT_CELL - 1}
                fill={heatColor(value)}
              />
              <text
                x={HEAT_MARGIN + j * HEAT_CELL + HEAT_CELL / 2}
                y={down + HEAT_CELL / 2 + 4}
                textAnchor="middle"
                {...EXPORT_TEXT}
                fill="#f2f4f8"
              >
                {value.toFixed(2)}
              </text>
            </g>
          ))}
        </g>
      );
    });
  return (
    <div>
    <div className="overflow-x-auto">
      <table className="border-collapse text-xs">
        <thead>
          <tr>
            <th className="p-1" />
            {labels.map((label) => (
              <th key={label} className="p-1 font-mono text-[10px] text-fg-muted" title={label}>
                {label.length > 6 ? `${label.slice(0, 5)}…` : label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th className="pr-2 text-right font-mono text-[10px] text-fg-muted" title={labels[i]}>
                {labels[i].length > 8 ? `${labels[i].slice(0, 7)}…` : labels[i]}
              </th>
              {row.map((value, j) => (
                <td
                  key={labels[j]}
                  title={`${labels[i]} × ${labels[j]}: ${value.toFixed(2)}`}
                  className="size-10 border border-white/5 text-center font-mono text-[10px] text-fg"
                  style={{ ...PRINT_EXACT, backgroundColor: heatColor(value) }}
                >
                  {value.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    <PngExport
      title={title}
      width={size}
      height={size - HEAT_MARGIN + HEAT_TOP}
      draw={draw}
    />
    </div>
  );
}
