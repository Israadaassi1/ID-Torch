"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

import { Discussion } from "@/components/discussion";
import { LineChart, SERIES_COLORS } from "@/components/line-chart";
import { datasetVersionMessage, LiveRegion } from "@/components/live-region";
import { SplitsCard } from "@/components/splits-card";
import { stratifyAvailability } from "@/lib/splits";
import { useSvgPngExport } from "@/lib/use-chart-export";
import { SummaryFacts } from "@/components/summary-facts";
import { Badge, Button, Card, ErrorText, Input, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { API_URL, useAuth } from "@/lib/auth-store";
import { columnStats, formatStat, type ColumnStats } from "@/lib/dataset-summary";
import { describeWaveform, waveformPath, type WaveformClip } from "@/lib/waveform";
import { DATASET_FILE_ACCEPT, uploadDatasetFile, uploadDatasetFolder } from "@/lib/upload";
import { studioSocket } from "@/lib/ws";

type Severity = "info" | "warning" | "critical";

const SEVERITY_TONE: Record<Severity, "default" | "warning" | "danger"> = {
  info: "default",
  warning: "warning",
  critical: "danger",
};

const STATUS_TONE: Record<string, Tone> = {
  uploading: "default",
  processing: "warning",
  ready: "success",
  failed: "danger",
};

// Mirrors studio_api.datasets.fetch.SUPPORTED_TORCHVISION_DATASETS — kept
// in sync by hand since this is a fixed, rarely-changing allowlist, not
// something worth a dedicated endpoint just to avoid the duplication.
const TORCHVISION_DATASETS = ["MNIST", "FashionMNIST", "KMNIST", "CIFAR10", "CIFAR100"];

export default function DataStudioPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null);
  const [selectedVersion, setSelectedVersion] = useState<string | null>(null);

  // Live updates: dataset/job events refresh the studio.
  useEffect(() => {
    return studioSocket.subscribe(`project:${projectId}`, (envelope) => {
      if (envelope.event.startsWith("dataset.") || envelope.event.startsWith("job.")) {
        void queryClient.invalidateQueries({ queryKey: ["datasets", projectId] });
        void queryClient.invalidateQueries({ queryKey: ["versions"] });
        void queryClient.invalidateQueries({ queryKey: ["analysis"] });
      }
    });
  }, [projectId, queryClient]);

  const datasets = useQuery({
    queryKey: ["datasets", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/datasets", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const activeDataset =
    datasets.data?.find((d) => d.id === selectedDataset) ?? datasets.data?.[0] ?? null;

  return (
    <div className="@container">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 lg:@2xl:flex-row">
        <aside className="lg:@2xl:w-64 lg:@2xl:shrink-0">
          <DatasetList
            projectId={projectId}
            datasets={datasets.data ?? []}
            activeId={activeDataset?.id ?? null}
            onSelect={(id) => {
              setSelectedDataset(id);
              setSelectedVersion(null);
            }}
          />
        </aside>
        {/* A `div`, not `main`: the app shell (`layout.tsx`) already owns the
            page's one `<main>` landmark. */}
        <div className="min-w-0 lg:@2xl:flex-1">
          {activeDataset ? (
            <DatasetDetail
              key={activeDataset.id}
              projectId={projectId}
              dataset={activeDataset}
              selectedVersion={selectedVersion}
              onSelectVersion={setSelectedVersion}
            />
          ) : (
            <Card className="p-10 text-center text-sm text-fg-secondary">
              Create a dataset to get started — upload a CSV, an image archive, or text.
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function DatasetList({
  projectId,
  datasets,
  activeId,
  onSelect,
}: {
  projectId: string;
  datasets: { id: string; name: string; modality: string | null }[];
  activeId: string | null;
  onSelect: (id: string) => void;
}) {
  const queryClient = useQueryClient();
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<"upload" | "url" | "torchvision">("upload");

  const create = useMutation({
    mutationFn: async (body: { name: string; source: "upload" | "url" | "torchvision"; source_ref: string | null }) => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/datasets", {
        params: { path: { project_id: projectId } },
        body,
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      setCreating(false);
      setError(null);
      setSource("upload");
      void queryClient.invalidateQueries({ queryKey: ["datasets", projectId] });
      onSelect(data.id);
    },
    onError: (err) => setError(errorMessage(err)),
  });

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <h1 className="text-sm font-semibold text-fg">Datasets</h1>
        <Button variant="ghost" onClick={() => setCreating((v) => !v)}>
          {creating ? "×" : "+"}
        </Button>
      </div>
      {creating && (
        <form
          className="flex flex-col gap-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            const form = new FormData(e.currentTarget);
            create.mutate({
              name: String(form.get("name")),
              source,
              source_ref: source === "upload" ? null : String(form.get("source_ref") || ""),
            });
          }}
        >
          <Input name="name" placeholder="Dataset name" required autoFocus />
          <select
            className="rounded-md border border-white/10 bg-elevated px-2 py-1.5 text-xs text-fg-secondary"
            value={source}
            onChange={(e) => setSource(e.target.value as typeof source)}
          >
            <option value="upload">Upload a file</option>
            <option value="url">From a URL</option>
            <option value="torchvision">Torchvision built-in</option>
          </select>
          {source === "url" && (
            <Input
              name="source_ref"
              placeholder="https://example.com/data.csv"
              type="url"
              required
            />
          )}
          {source === "torchvision" && (
            <select
              name="source_ref"
              required
              defaultValue=""
              className="rounded-md border border-white/10 bg-elevated px-2 py-1.5 text-xs text-fg-secondary"
            >
              <option value="" disabled>
                Choose a dataset…
              </option>
              {TORCHVISION_DATASETS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          )}
          <Button type="submit" disabled={create.isPending}>
            {create.isPending ? "Creating…" : "Create"}
          </Button>
          <ErrorText>{error}</ErrorText>
        </form>
      )}
      <ul className="flex flex-col gap-1 max-h-48 overflow-y-auto lg:@2xl:max-h-none lg:@2xl:overflow-visible">
        {datasets.map((d) => (
          <li key={d.id}>
            <button
              onClick={() => onSelect(d.id)}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                d.id === activeId
                  ? "bg-primary/15 text-primary"
                  : "text-fg-secondary hover:bg-white/5 hover:text-fg"
              }`}
            >
              <span className="truncate">{d.name}</span>
              {d.modality && <Badge>{d.modality}</Badge>}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function DatasetDetail({
  projectId,
  dataset,
  selectedVersion,
  onSelectVersion,
}: {
  projectId: string;
  dataset: { id: string; name: string; modality: string | null; source: string; source_ref: string | null };
  selectedVersion: string | null;
  onSelectVersion: (id: string) => void;
}) {
  const versions = useQuery({
    queryKey: ["versions", dataset.id],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/datasets/{dataset_id}/versions", {
        params: { path: { dataset_id: dataset.id } },
      });
      if (error) throw error;
      return data;
    },
  });

  const active =
    versions.data?.find((v) => v.id === selectedVersion) ?? versions.data?.[0] ?? null;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div className="flex items-center gap-2 min-w-0 flex-wrap">
          <h2 className="text-lg font-semibold text-fg min-w-0 break-words">{dataset.name}</h2>
          {dataset.source !== "upload" && (
            <span title={dataset.source_ref ?? undefined}>
              <Badge>
                {dataset.source === "url" ? "from URL" : `torchvision: ${dataset.source_ref}`}
              </Badge>
            </span>
          )}
        </div>
        {dataset.source === "upload" && <UploadButton datasetId={dataset.id} />}
      </div>

      {versions.data && versions.data.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {versions.data.map((v) => (
            <button
              key={v.id}
              onClick={() => onSelectVersion(v.id)}
              className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-sm transition-colors ${
                v.id === active?.id
                  ? "border-primary/50 bg-primary/10 text-fg"
                  : "border-white/10 text-fg-secondary hover:bg-white/5"
              }`}
            >
              v{v.version}
              <Badge tone={STATUS_TONE[v.status] ?? "default"}>{v.status}</Badge>
            </button>
          ))}
        </div>
      )}

      {active ? (
        <VersionDetail version={active} onSelectVersion={onSelectVersion} />
      ) : (
        <Card className="p-8 text-center text-sm text-fg-secondary">
          No versions yet — upload a file to create v1.
        </Card>
      )}

      <div className="overflow-x-auto break-words">
        <Discussion projectId={projectId} targetType="dataset" targetId={dataset.id} />
      </div>
    </div>
  );
}

function UploadButton({ datasetId }: { datasetId: string }) {
  const queryClient = useQueryClient();
  const inputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");

  async function run(label: string, upload: (onProgress: (f: number) => void) => Promise<string>) {
    setError(null);
    setProgress(0);
    setAnnounce(`Uploading ${label}…`);
    try {
      await upload(setProgress);
      setAnnounce("Upload complete. Analyzing the file…");
      void queryClient.invalidateQueries({ queryKey: ["versions", datasetId] });
    } catch (err) {
      setAnnounce("");
      setError(err instanceof Error ? err.message : errorMessage(err));
    } finally {
      setProgress(null);
    }
  }

  return (
    <div className="flex items-center gap-3 flex-wrap">
      <LiveRegion message={announce} />
      <ErrorText>{error}</ErrorText>
      {progress !== null ? (
        <div className="flex items-center gap-2">
          <div className="h-1.5 w-36 overflow-hidden rounded-full bg-white/10">
            <motion.div
              className="h-full bg-primary"
              animate={{ width: `${Math.round(progress * 100)}%` }}
            />
          </div>
          <span className="text-xs text-fg-muted">{Math.round(progress * 100)}%</span>
        </div>
      ) : (
        <>
          <Button onClick={() => inputRef.current?.click()}>Upload file</Button>
          <Button variant="ghost" onClick={() => folderInputRef.current?.click()}>
            Upload folder
          </Button>
        </>
      )}
      <input
        ref={inputRef}
        type="file"
        hidden
        accept={DATASET_FILE_ACCEPT}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void run(file.name, (onProgress) => uploadDatasetFile(datasetId, file, onProgress));
          e.target.value = "";
        }}
      />
      {/* webkitdirectory isn't in the DOM lib types yet — set it imperatively. */}
      <input
        ref={(el) => {
          folderInputRef.current = el;
          if (el) {
            el.setAttribute("webkitdirectory", "");
            el.setAttribute("directory", "");
          }
        }}
        type="file"
        hidden
        multiple
        onChange={(e) => {
          const files = e.target.files;
          if (files && files.length > 0) {
            const first = files[0] as File & { webkitRelativePath?: string };
            const root = first.webkitRelativePath?.split("/")[0] || "folder";
            void run(`${root}/ (${files.length} files)`, (onProgress) =>
              uploadDatasetFolder(datasetId, files, root, onProgress),
            );
          }
          e.target.value = "";
        }}
      />
    </div>
  );
}

function VersionDetail({
  version,
  onSelectVersion,
}: {
  onSelectVersion: (id: string) => void;
  version: {
    id: string;
    dataset_id: string;
    splits: Record<string, unknown> | null;
    status: string;
    num_samples: number | null;
    size_bytes: number | null;
    schema_info: Record<string, unknown> | null;
    error: string | null;
  };
}) {
  const analysis = useQuery({
    queryKey: ["analysis", version.id],
    enabled: version.status === "ready",
    queryFn: async () => {
      const { data, error } = await api.GET(
        "/api/v1/dataset-versions/{version_id}/analysis",
        { params: { path: { version_id: version.id } } },
      );
      if (error) throw error;
      return data;
    },
  });

  if (version.status === "failed") {
    return (
      <Card className="border-danger/30 p-5">
        <LiveRegion message={datasetVersionMessage(version.status)} />
        <p className="mb-1 text-sm font-medium text-danger">Ingest failed</p>
        <p className="font-mono text-xs text-fg-secondary break-words">{version.error}</p>
      </Card>
    );
  }
  if (version.status !== "ready") {
    return (
      <Card className="p-8 text-center">
        <LiveRegion message={datasetVersionMessage(version.status)} />
        <span className="text-sm text-fg-secondary">
          Analyzing your data… charts and findings will appear here.
        </span>
      </Card>
    );
  }

  const findings = (analysis.data?.findings ?? []) as {
    kind: string;
    severity: Severity;
    message: string;
  }[];

  return (
    <div className="flex flex-col gap-4">
      <LiveRegion message={datasetVersionMessage(version.status)} />
      <div className="flex gap-4 text-sm text-fg-secondary">
        {version.num_samples !== null && (
          <span>
            <strong className="text-fg">{version.num_samples.toLocaleString()}</strong> samples
          </span>
        )}
        {version.size_bytes !== null && (
          <span>
            <strong className="text-fg">{(version.size_bytes / 1024).toFixed(1)}</strong> KiB
          </span>
        )}
      </div>

      {findings.length > 0 && (
        <Card className="p-4">
          <h3 className="mb-3 text-sm font-medium text-fg-secondary">Findings</h3>
          <ul className="flex flex-col gap-2">
            {findings.map((f, i) => (
              <li key={i} className="flex items-start gap-2 text-sm">
                <Badge tone={SEVERITY_TONE[f.severity] ?? "default"}>{f.kind}</Badge>
                <span className="text-fg-secondary min-w-0 break-words">{f.message}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}

      <SummaryFacts summary={analysis.data?.summary} />

      <SchemaCard schema={version.schema_info} stats={columnStats(analysis.data?.summary)} />

      <SplitsCard
        key={version.id}
        datasetId={version.dataset_id}
        versionId={version.id}
        numSamples={version.num_samples}
        splits={version.splits}
        stratify={stratifyAvailability(analysis.data?.summary, version.schema_info)}
        onCreated={onSelectVersion}
      />

      {analysis.data?.viz_manifest && (
        <ChartsSection
          versionId={version.id}
          manifest={analysis.data.viz_manifest as ChartManifest}
        />
      )}

      {analysis.data?.report_md && (
        <Card className="p-5">
          <h3 className="mb-3 text-sm font-medium text-primary">AI analysis</h3>
          <div className="markdown-body max-w-none overflow-x-auto break-words">
            <ReactMarkdown>{analysis.data.report_md}</ReactMarkdown>
          </div>
        </Card>
      )}
    </div>
  );
}

type ChartManifest = { charts: { key: string; type: string; title: string }[] };

type ChartPayload = {
  key: string;
  type: string;
  title: string;
  labels?: string[];
  values?: number[];
  bin_edges?: number[];
  counts?: number[];
  matrix?: number[][];
  classes?: { label: string; samples: { name: string; thumbnail_png: string }[] }[];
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

function ChartsSection({
  versionId,
  manifest,
}: {
  versionId: string;
  manifest: ChartManifest;
}) {
  const charts = useQuery({
    queryKey: ["charts", versionId],
    queryFn: async () => {
      const token = await useAuth.getState().ensureFreshToken();
      const loaded = await Promise.all(
        manifest.charts.map(async (c) => {
          // The API 307-redirects to a presigned storage URL; fetch follows.
          const res = await fetch(
            `${API_URL}/api/v1/dataset-versions/${versionId}/viz/${c.key}`,
            { headers: token ? { authorization: `Bearer ${token}` } : {} },
          );
          if (!res.ok) return null;
          return (await res.json()) as ChartPayload;
        }),
      );
      return loaded.filter((c): c is ChartPayload => c !== null);
    },
  });

  if (!charts.data?.length) return null;

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {charts.data.map((chart) => (
        <Card
          key={chart.key}
          className={`p-4 ${
            ["heatmap", "gallery", "timeseries", "projection", "waveform"].includes(chart.type)
              ? "lg:col-span-2"
              : ""
          }`}
        >
          <h3 className="mb-3 text-sm font-medium text-fg-secondary">{chart.title}</h3>
          {chart.type === "bar" && chart.labels && chart.values && (
            <BarList labels={chart.labels} values={chart.values} />
          )}
          {chart.type === "histogram" && chart.counts && chart.bin_edges && (
            <Histogram counts={chart.counts} edges={chart.bin_edges} />
          )}
          {chart.type === "heatmap" && chart.labels && chart.matrix && (
            <Heatmap labels={chart.labels} matrix={chart.matrix} />
          )}
          {chart.type === "gallery" && chart.classes && (
            <ImageGallery classes={chart.classes} />
          )}
          {chart.type === "waveform" && chart.clips && (
            <Waveforms clips={chart.clips} undrawable={chart.undrawable ?? 0} />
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
        </Card>
      ))}
    </div>
  );
}

function BarList({ labels, values }: { labels: string[]; values: number[] }) {
  const max = Math.max(...values, 1);
  return (
    <ul className="flex flex-col gap-2">
      {labels.map((label, i) => (
        <li key={label} className="flex items-center gap-3 text-sm">
          <span className="w-24 truncate font-mono text-xs text-fg">{label}</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/8">
            <div
              className="h-full rounded-full bg-accent/70"
              style={{ width: `${(values[i] / max) * 100}%` }}
            />
          </div>
          <span className="w-12 text-right text-xs text-fg-muted">{values[i]}</span>
        </li>
      ))}
    </ul>
  );
}

function Histogram({ counts, edges }: { counts: number[]; edges: number[] }) {
  const max = Math.max(...counts, 1);
  const fmt = (n: number) =>
    Math.abs(n) >= 1000 ? n.toExponential(1) : Number(n.toFixed(2)).toString();
  return (
    <div>
      <div className="flex h-24 items-end gap-0.5">
        {counts.map((count, i) => (
          <div
            key={i}
            title={`${fmt(edges[i])}–${fmt(edges[i + 1])}: ${count}`}
            className="flex-1 rounded-t bg-primary/60"
            style={{ height: `${(count / max) * 100}%` }}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[10px] text-fg-muted">
        <span>{fmt(edges[0])}</span>
        <span>{fmt(edges[edges.length - 1])}</span>
      </div>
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
  // it exports through the same helper. The image gallery is the one chart
  // type this cannot apply to, being raster already.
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
            index < 0 ? "var(--color-fg-muted)" : SERIES_COLORS[index % SERIES_COLORS.length];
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
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-fg-secondary">
        {labels.map((label, i) => (
          <span key={label} className="flex items-center gap-1.5">
            <span
              className="inline-block size-2"
              style={{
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

function ImageGallery({
  classes,
}: {
  classes: { label: string; samples: { name: string; thumbnail_png: string }[] }[];
}) {
  return (
    <div className="flex flex-col gap-4">
      {classes.map((entry) => (
        <div key={entry.label} className="flex flex-col gap-2">
          <h4 className="font-mono text-xs text-fg-muted">
            {entry.label}{" "}
            <span className="text-fg-muted/70">
              ({entry.samples.length} shown)
            </span>
          </h4>
          <ul className="flex flex-wrap gap-2">
            {entry.samples.map((sample) => (
              <li key={sample.name}>
                {/* Thumbnails are inlined data: URIs from the stored chart,
                    so next/image would have nothing to optimize. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={sample.thumbnail_png}
                  alt={`Sample from class ${entry.label}: ${sample.name}`}
                  title={sample.name}
                  className="size-16 rounded border border-white/10 object-contain bg-white/5"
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
function Waveforms({ clips, undrawable }: { clips: WaveformClip[]; undrawable: number }) {
  const byClass = new Map<string, WaveformClip[]>();
  for (const clip of clips) byClass.set(clip.label, [...(byClass.get(clip.label) ?? []), clip]);
  return (
    <div className="flex flex-col gap-4">
      {[...byClass.entries()].map(([label, group]) => (
        <div key={label} className="flex flex-col gap-2">
          <h4 className="font-mono text-xs text-fg-muted">
            {label} <span className="text-fg-muted/70">({group.length} shown)</span>
          </h4>
          <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {group.map((clip) => {
              const description = describeWaveform(clip);
              return (
                <li key={clip.name} className="flex flex-col gap-1">
                  <svg
                    viewBox={`0 0 ${WAVE_W} ${WAVE_H}`}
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

function Heatmap({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const cellColor = (value: number) => {
    const intensity = Math.min(1, Math.abs(value));
    const tone = value >= 0 ? "var(--color-primary)" : "var(--color-danger)";
    return { backgroundColor: tone, opacity: 0.15 + intensity * 0.6 };
  };
  return (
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
                  style={cellColor(value)}
                >
                  {value.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SchemaCard({
  schema,
  stats = {},
}: {
  schema: Record<string, unknown> | null;
  stats?: Record<string, ColumnStats>;
}) {
  if (!schema) return null;

  if (schema.kind === "tabular" && Array.isArray(schema.columns)) {
    const columns = schema.columns as {
      name: string;
      dtype: string;
      null_count: number;
      unique_count: number;
    }[];
    const hasStats = Object.keys(stats).length > 0;
    return (
      <Card className="overflow-x-auto p-4">
        <h3 className="mb-3 text-sm font-medium text-fg-secondary">Columns</h3>
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="text-xs text-fg-muted">
              <th className="pb-2 pr-4 font-medium">name</th>
              <th className="pb-2 pr-4 font-medium">dtype</th>
              <th className="pb-2 pr-4 font-medium">nulls</th>
              <th className="pb-2 pr-4 font-medium">unique</th>
              {hasStats && (
                <>
                  <th className="pb-2 pr-4 font-medium">mean</th>
                  <th className="pb-2 pr-4 font-medium">std</th>
                  <th className="pb-2 pr-4 font-medium">min</th>
                  <th className="pb-2 font-medium">max</th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {columns.map((c) => (
              <tr key={c.name} className="border-t border-white/5">
                <td className="py-1.5 pr-4 font-mono text-xs text-fg">{c.name}</td>
                <td className="py-1.5 pr-4 text-fg-secondary">{c.dtype}</td>
                <td className="py-1.5 pr-4 text-fg-secondary">{c.null_count}</td>
                <td className="py-1.5 pr-4 text-fg-secondary">{c.unique_count}</td>
                {hasStats && (
                  <>
                    <td className="py-1.5 pr-4 font-mono text-xs text-fg-secondary">{formatStat(stats[c.name]?.mean)}</td>
                    <td className="py-1.5 pr-4 font-mono text-xs text-fg-secondary">{formatStat(stats[c.name]?.std)}</td>
                    <td className="py-1.5 pr-4 font-mono text-xs text-fg-secondary">{formatStat(stats[c.name]?.min)}</td>
                    <td className="py-1.5 font-mono text-xs text-fg-secondary">{formatStat(stats[c.name]?.max)}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    );
  }

  // Folder-per-class archives of any media kind (R4.2): images, clips, videos.
  if (
    (schema.kind === "image_folder" || schema.kind === "audio_folder" || schema.kind === "video_folder") &&
    schema.class_counts
  ) {
    const counts = schema.class_counts as Record<string, number>;
    const max = Math.max(...Object.values(counts), 1);
    return (
      <Card className="p-4">
        <h3 className="mb-3 text-sm font-medium text-fg-secondary">Classes</h3>
        <ul className="flex flex-col gap-2">
          {Object.entries(counts).map(([label, count]) => (
            <li key={label} className="flex items-center gap-3 text-sm">
              <span className="w-28 truncate font-mono text-xs text-fg">{label}</span>
              <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/8">
                <div
                  className="h-full rounded-full bg-accent/70"
                  style={{ width: `${(count / max) * 100}%` }}
                />
              </div>
              <span className="w-10 text-right text-xs text-fg-muted">{count}</span>
            </li>
          ))}
        </ul>
      </Card>
    );
  }

  return null;
}
