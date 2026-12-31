"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";

import { Button, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import type { components } from "@/lib/api/schema";
import {
  METHOD_LABEL,
  REGION_LAYOUTS,
  attentionOpacity,
  barPercent,
  methodsFor,
  parseNumberList,
  safePngSrc,
  scalePoints,
  stripDataUriPrefix,
  toModality,
  type AttentionSample,
  type EmbeddingPoint,
  type ExplainMethod,
  type ExplanationResult,
  type HeatSample,
  type ImportanceRow,
  type Modality,
} from "@/lib/explain";

type InspectorKind = Modality | "seq2seq" | "regions";

type Explanation = {
  id: string;
  method: string;
  status: string;
  error: string | null;
  result: ExplanationResult | null;
};

/** Dataset modality of a registry version: run → dataset version → dataset.
 * A seq2seq model's data is a table, and one that answers per region has
 * images like a classifier's, so there the task or the layout decides. */
function useModality(runId: string | null): InspectorKind | "unsupported" | null {
  const run = useQuery({
    queryKey: ["run", runId],
    enabled: !!runId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/runs/{run_id}", {
        params: { path: { run_id: runId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  const datasetVersionId = run.data?.dataset_version_id ?? null;
  const version = useQuery({
    queryKey: ["dataset-version", datasetVersionId],
    enabled: !!datasetVersionId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/dataset-versions/{version_id}", {
        params: { path: { version_id: datasetVersionId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  const datasetId = version.data?.dataset_id ?? null;
  const dataset = useQuery({
    queryKey: ["dataset", datasetId],
    enabled: !!datasetId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/datasets/{dataset_id}", {
        params: { path: { dataset_id: datasetId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  const modelId = run.data?.ml_model_id ?? null;
  const model = useQuery({
    queryKey: ["model", modelId],
    enabled: !!modelId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/models/{model_id}", {
        params: { path: { model_id: modelId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  if (!runId) return "tabular";
  if (model.data?.task === "seq2seq") return "seq2seq";
  if (model.isLoading) return null;
  if (!datasetVersionId) return "tabular";
  if (!dataset.data) return null;
  if (REGION_LAYOUTS.includes(String(version.data?.schema_info?.kind))) return "regions";
  return toModality(dataset.data.modality);
}

export function ExplainPanel({
  versionId,
  runId,
}: {
  versionId: string;
  runId: string | null;
}) {
  const queryClient = useQueryClient();
  const modality = useModality(runId);
  const [picked, setPicked] = useState<ExplainMethod | null>(null);
  const [error, setError] = useState<string | null>(null);

  const explanations = useQuery({
    queryKey: ["explanations", versionId],
    queryFn: async () => {
      const { data, error } = await api.GET(
        "/api/v1/registry-versions/{version_id}/explanations",
        { params: { path: { version_id: versionId } } },
      );
      if (error) throw error;
      return data as Explanation[];
    },
    refetchInterval: (q) =>
      (q.state.data ?? []).some((e) => e.status === "running") ? 2000 : false,
  });

  const explain = useMutation({
    mutationFn: async (method: ExplainMethod) => {
      const { error } = await api.POST("/api/v1/registry-versions/{version_id}/explain", {
        params: { path: { version_id: versionId } },
        body: { method },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["explanations", versionId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  if (!modality) return <p className="mt-2 text-xs text-fg-muted">Loading…</p>;
  if (modality === "unsupported") {
    return (
      <p className="mt-2 text-xs text-fg-muted">
        Explanations and the prediction inspector aren&apos;t available for video models yet.
      </p>
    );
  }

  if (modality === "seq2seq") {
    return (
      <div className="mt-2 flex flex-col gap-3 border-t border-white/8 pt-2">
        <p className="text-xs text-fg-muted">
          No explanation methods for text-to-text models yet. The inspector below answers a
          text of your own.
        </p>
        <PredictionInspector versionId={versionId} modality={modality} />
      </div>
    );
  }

  if (modality === "regions") {
    return (
      <div className="mt-2 flex flex-col gap-3 border-t border-white/8 pt-2">
        <p className="text-xs text-fg-muted">
          No explanation methods for segmentation and detection models yet. The inspector below
          shows what the model finds in an image of your own.
        </p>
        <PredictionInspector versionId={versionId} modality={modality} />
      </div>
    );
  }

  if (modality === "audio") {
    return (
      <div className="mt-2 flex flex-col gap-3 border-t border-white/8 pt-2">
        <p className="text-xs text-fg-muted">
          No explanation methods for audio models yet — the inspector below runs the model
          on a clip of your own.
        </p>
        <PredictionInspector versionId={versionId} modality={modality} />
      </div>
    );
  }

  const methods = methodsFor(modality);
  const method = picked && methods.includes(picked) ? picked : methods[0];
  // The list is newest-first, so find() yields the latest run of this method.
  const latest = explanations.data?.find((e) => e.method === method);
  const busy = explain.isPending || latest?.status === "running";

  return (
    <div className="mt-2 flex flex-col gap-3 border-t border-white/8 pt-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1">
          {methods.map((m) => (
            <button
              key={m}
              onClick={() => setPicked(m)}
              className={`rounded-md px-2 py-0.5 text-xs transition-colors ${
                m === method
                  ? "bg-primary/15 text-primary"
                  : "text-fg-secondary hover:bg-white/5 hover:text-fg"
              }`}
            >
              {METHOD_LABEL[m]}
            </button>
          ))}
        </div>
        <button
          className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5 disabled:opacity-40"
          disabled={busy}
          onClick={() => explain.mutate(method)}
        >
          {latest ? "Recompute" : "Compute"}
        </button>
      </div>

      <ErrorText>{error}</ErrorText>
      {latest?.status === "failed" && (
        <p className="text-xs text-danger">{latest.error ?? "Explanation failed."}</p>
      )}
      {latest?.status === "running" && <p className="text-xs text-fg-muted">Computing…</p>}
      {!latest && (
        <p className="text-xs text-fg-muted">
          No {METHOD_LABEL[method].toLowerCase()} yet — compute one to see what drives
          predictions.
        </p>
      )}
      {latest?.status === "ready" && latest.result && <ResultView result={latest.result} />}

      <PredictionInspector versionId={versionId} modality={modality} />
    </div>
  );
}

function ResultView({ result }: { result: ExplanationResult }) {
  switch (result.method) {
    case "permutation_importance":
      return (
        <ImportanceBars
          rows={result.features ?? []}
          caption={
            result.baseline_accuracy != null
              ? `Accuracy drop when a feature is shuffled · baseline ${result.baseline_accuracy.toFixed(3)}`
              : "Accuracy drop when a feature is shuffled"
          }
        />
      );
    case "shap":
      return <ShapView result={result} />;
    case "grad_cam":
    case "grad_cam_pp":
    case "saliency":
      return <HeatGrid samples={(result.samples ?? []) as HeatSample[]} layer={result.layer} />;
    case "activation_maps":
      return <ActivationMaps samples={(result.samples ?? []) as HeatSample[]} />;
    case "attention":
      return <AttentionView samples={(result.samples ?? []) as AttentionSample[]} />;
    case "embedding_projection":
      return <EmbeddingScatter points={result.points ?? []} />;
    default:
      return <p className="text-xs text-fg-muted">Unrecognised result format.</p>;
  }
}

function ImportanceBars({ rows, caption }: { rows: ImportanceRow[]; caption: string }) {
  const max = Math.max(0.0001, ...rows.map((r) => Math.abs(r.importance)));
  return (
    <div className="flex flex-col gap-1">
      <span className="text-xs text-fg-muted">{caption}</span>
      {rows.map((f) => (
        <div key={f.feature} className="flex items-center gap-2">
          <span className="w-24 shrink-0 truncate font-mono text-[11px] text-fg-secondary">
            {f.feature}
          </span>
          <div className="h-3 flex-1 overflow-hidden rounded bg-white/5">
            <div
              className="h-full rounded bg-accent/70"
              style={{ width: `${barPercent(f.importance, max)}%` }}
            />
          </div>
          <span className="w-12 shrink-0 text-right font-mono text-[11px] text-accent">
            {f.importance.toFixed(3)}
          </span>
        </div>
      ))}
    </div>
  );
}

function ShapView({ result }: { result: ExplanationResult }) {
  const [row, setRow] = useState(0);
  const local = result.local_explanations ?? [];
  const current = local.find((l) => l.row === row) ?? local[0];
  const max = Math.max(0.0001, ...(current?.contributions ?? []).map((c) => Math.abs(c.contribution)));
  return (
    <div className="flex flex-col gap-3">
      <ImportanceBars
        rows={result.global_importance ?? []}
        caption="Mean |SHAP value| per feature (global)"
      />
      {current && (
        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between">
            <span className="text-xs text-fg-muted">Why this row? (local, signed)</span>
            <select
              value={current.row}
              onChange={(e) => setRow(Number(e.target.value))}
              className="rounded border border-white/10 bg-elevated px-1.5 py-0.5 text-xs text-fg"
            >
              {local.map((l) => (
                <option key={l.row} value={l.row}>
                  row {l.row}
                </option>
              ))}
            </select>
          </div>
          {current.contributions.map((c) => (
            <div key={c.feature} className="flex items-center gap-2">
              <span className="w-24 shrink-0 truncate font-mono text-[11px] text-fg-secondary">
                {c.feature}
              </span>
              <div className="relative h-3 flex-1 rounded bg-white/5">
                <div className="absolute inset-y-0 left-1/2 w-px bg-white/20" />
                <div
                  className={`absolute inset-y-0 rounded ${
                    c.contribution >= 0 ? "bg-success/70" : "bg-danger/70"
                  }`}
                  style={{
                    width: `${(Math.abs(c.contribution) / max) * 50}%`,
                    left: c.contribution >= 0 ? "50%" : undefined,
                    right: c.contribution < 0 ? "50%" : undefined,
                  }}
                />
              </div>
              <span className="w-14 shrink-0 text-right font-mono text-[11px] text-fg-secondary">
                {c.contribution > 0 ? "+" : ""}
                {c.contribution.toFixed(3)}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function PngImage({ src, alt }: { src: unknown; alt: string }) {
  const safe = safePngSrc(src);
  if (!safe) return null;
  // eslint-disable-next-line @next/next/no-img-element -- worker-generated data: URI
  return <img src={safe} alt={alt} className="size-full rounded object-cover [image-rendering:pixelated]" />;
}

function HeatGrid({ samples, layer }: { samples: HeatSample[]; layer?: string }) {
  if (samples.length === 0) return <p className="text-xs text-fg-muted">No samples.</p>;
  return (
    <div className="flex flex-col gap-2">
      {layer && <span className="text-xs text-fg-muted">Attribution target: {layer}</span>}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        {samples.map((s, i) => (
          <figure key={i} className="flex flex-col gap-1">
            <div className="grid grid-cols-2 gap-1">
              <div className="aspect-square">
                <PngImage src={s.original_png} alt={`${s.true_class} original`} />
              </div>
              <div className="aspect-square">
                <PngImage src={s.heatmap_png} alt={`${s.true_class} attribution`} />
              </div>
            </div>
            <figcaption className="text-[11px] text-fg-muted">
              <span className="text-fg-secondary">{s.true_class}</span>
              {s.predicted_class && (
                <>
                  {" → "}
                  <span
                    className={
                      s.predicted_class === s.true_class ? "text-success" : "text-danger"
                    }
                  >
                    {s.predicted_class}
                  </span>
                </>
              )}
              {s.confidence != null && ` · ${(s.confidence * 100).toFixed(0)}%`}
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}

function ActivationMaps({ samples }: { samples: HeatSample[] }) {
  if (samples.length === 0) return <p className="text-xs text-fg-muted">No samples.</p>;
  return (
    <div className="flex flex-col gap-3">
      {samples.map((s, i) => (
        <div key={i} className="flex flex-col gap-1">
          <span className="text-[11px] text-fg-secondary">{s.true_class}</span>
          <div className="flex gap-2 overflow-x-auto">
            <figure className="w-20 shrink-0">
              <div className="aspect-square">
                <PngImage src={s.original_png} alt={`${s.true_class} original`} />
              </div>
              <figcaption className="text-[10px] text-fg-muted">input</figcaption>
            </figure>
            {(s.layers ?? []).map((l) => (
              <figure key={l.layer} className="w-20 shrink-0">
                <div className="aspect-square">
                  <PngImage src={l.heatmap_png} alt={`${l.layer} activation`} />
                </div>
                <figcaption className="truncate text-[10px] text-fg-muted">{l.layer}</figcaption>
              </figure>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

/** "All heads (mean)" or one specific head, within one layer. */
type AttentionSelection = { layerIndex: number; headIndex: number | null };

function weightsFor(sample: AttentionSample, selection: AttentionSelection | null): number[] {
  if (!selection || !sample.layers) return sample.attention;
  const layer = sample.layers.find((l) => l.layer_index === selection.layerIndex);
  if (!layer) return sample.attention;
  if (selection.headIndex === null) return layer.attention_mean;
  return layer.heads.find((h) => h.head_index === selection.headIndex)?.attention ?? layer.attention_mean;
}

function TokenAttention({ tokens, weights }: { tokens: string[]; weights: number[] }) {
  const opacity = attentionOpacity(weights);
  return (
    <div className="flex flex-wrap gap-1">
      {tokens.map((tok, j) => (
        <span
          key={j}
          title={`attention ${weights[j]?.toFixed(3) ?? "0"}`}
          className="rounded px-1 py-0.5 font-mono text-[11px] text-fg"
          style={{ backgroundColor: `rgba(124, 92, 255, ${0.08 + 0.7 * (opacity[j] ?? 0)})` }}
        >
          {tok}
        </span>
      ))}
    </div>
  );
}

function AttentionView({ samples }: { samples: AttentionSample[] }) {
  const layers = samples[0]?.layers;
  const [selection, setSelection] = useState<AttentionSelection | null>(null);
  if (samples.length === 0) return <p className="text-xs text-fg-muted">No samples.</p>;

  const active = selection ?? (layers ? { layerIndex: layers.length - 1, headIndex: null } : null);

  return (
    <div className="flex flex-col gap-3">
      {layers && layers.length > 0 && (
        <div className="flex items-center gap-2 text-xs text-fg-muted">
          <span>Layer</span>
          <select
            value={active?.layerIndex ?? 0}
            onChange={(e) =>
              setSelection({ layerIndex: Number(e.target.value), headIndex: active?.headIndex ?? null })
            }
            className="rounded border border-white/10 bg-elevated px-1.5 py-0.5 text-xs text-fg"
          >
            {layers.map((l) => (
              <option key={l.layer_index} value={l.layer_index}>
                {l.layer_index + 1} of {layers.length}
              </option>
            ))}
          </select>
          <span>Head</span>
          <select
            value={active?.headIndex ?? "mean"}
            onChange={(e) =>
              setSelection({
                layerIndex: active?.layerIndex ?? layers.length - 1,
                headIndex: e.target.value === "mean" ? null : Number(e.target.value),
              })
            }
            className="rounded border border-white/10 bg-elevated px-1.5 py-0.5 text-xs text-fg"
          >
            <option value="mean">All heads (mean)</option>
            {(layers.find((l) => l.layer_index === active?.layerIndex)?.heads ?? []).map((h) => (
              <option key={h.head_index} value={h.head_index}>
                Head {h.head_index + 1}
              </option>
            ))}
          </select>
        </div>
      )}
      {samples.map((s, i) => {
        const weights = weightsFor(s, active);
        return (
          <div key={i} className="flex flex-col gap-1">
            <TokenAttention tokens={s.tokens} weights={weights} />
            <span className="text-[11px] text-fg-muted">
              {s.true_class} →{" "}
              <span className={s.predicted_class === s.true_class ? "text-success" : "text-danger"}>
                {s.predicted_class}
              </span>
            </span>
          </div>
        );
      })}
    </div>
  );
}

const PALETTE = ["#7c5cff", "#22d3ee", "#34d399", "#fbbf24", "#f87171", "#f472b6", "#a3e635", "#60a5fa"];

function EmbeddingScatter({ points }: { points: EmbeddingPoint[] }) {
  const SIZE = 280;
  const labels = [...new Set(points.map((p) => p.label))];
  const scaled = scalePoints(points, SIZE);
  if (scaled.length === 0) return <p className="text-xs text-fg-muted">No points.</p>;
  return (
    <div className="flex flex-col gap-2">
      <span className="text-xs text-fg-muted">
        2-D projection of the penultimate layer · {points.length} samples
      </span>
      <svg
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        role="img"
        aria-label="Embedding projection"
        className="w-full max-w-sm rounded-lg bg-base"
      >
        {scaled.map((p, i) => (
          <circle
            key={i}
            cx={p.cx}
            cy={p.cy}
            r={3.5}
            fill={PALETTE[labels.indexOf(p.label) % PALETTE.length]}
            fillOpacity={0.8}
          >
            <title>{p.label}</title>
          </circle>
        ))}
      </svg>
      <div className="flex flex-wrap gap-3">
        {labels.map((l, i) => (
          <span key={l} className="flex items-center gap-1 text-[11px] text-fg-secondary">
            <span
              className="size-2 rounded-full"
              style={{ backgroundColor: PALETTE[i % PALETTE.length] }}
            />
            {l}
          </span>
        ))}
      </div>
    </div>
  );
}

type Prediction = components["schemas"]["PredictSampleResponse"];

/** What a segmentation or detection model found: the picture as the model saw
 * it, with the mask painted or the boxes drawn, and a list saying the same. */
function RegionsView({ result }: { result: Prediction }) {
  const found = result.boxes ?? result.regions ?? [];
  const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
  return (
    <div className="flex flex-col gap-2">
      <div className="flex max-w-md gap-2">
        {result.overlay_png && (
          <div className="flex-1">
            <PngImage src={result.original_png} alt="Uploaded sample" />
          </div>
        )}
        <div className="relative max-w-60 flex-1 self-start">
          <PngImage
            src={result.overlay_png ?? result.original_png}
            alt={result.boxes ? "Uploaded sample with the boxes found" : "Predicted mask"}
          />
          {result.boxes?.map(({ box: [left, top, right, bottom], color }, i) => (
            <div
              key={i}
              aria-hidden
              data-testid="found-box"
              className="absolute border-2"
              style={{
                left: `${left * 100}%`,
                top: `${top * 100}%`,
                width: `${(right - left) * 100}%`,
                height: `${(bottom - top) * 100}%`,
                borderColor: color,
              }}
            />
          ))}
        </div>
      </div>
      {result.boxes?.length === 0 && (
        <p className="text-xs text-fg-muted">The model found nothing it is at least 25% sure of.</p>
      )}
      <ul className="flex flex-col gap-1">
        {found.map((item, i) => (
          <li key={i} className="flex items-center gap-2 text-xs text-fg-secondary">
            <span
              aria-hidden
              className="size-2.5 shrink-0 rounded-sm border border-white/20"
              style={item.color ? { backgroundColor: item.color } : undefined}
            />
            <strong className="text-fg">{item.label}</strong>
            {"share" in item && `${percent(item.share)} of the image · `}
            {percent(item.confidence)} confident
          </li>
        ))}
      </ul>
    </div>
  );
}

function PredictionInspector({
  versionId,
  modality,
}: {
  versionId: string;
  modality: InspectorKind;
}) {
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  // FR-11.5: an explanation for the exact sample just entered — Grad-CAM/
  // saliency for images, attention for text. Defaults on for both — the
  // whole point of an "inspector" is seeing why, not just what — and stays
  // a per-request choice (rather than something the backend always
  // computes) since it's extra work the caller might not always want.
  const [explainMethod, setExplainMethod] = useState<
    "grad_cam" | "grad_cam_pp" | "saliency" | "attention" | ""
  >(
    modality === "text" ? "attention" : "grad_cam",
  );
  const fileRef = useRef<HTMLInputElement>(null);

  const predict = useMutation({
    mutationFn: async (input: {
      inputs?: number[];
      image_base64?: string;
      audio_base64?: string;
      text?: string;
      explain_method?: string;
    }) => {
      const { data, error } = await api.POST(
        "/api/v1/registry-versions/{version_id}/predict-sample",
        { params: { path: { version_id: versionId } }, body: input },
      );
      if (error) throw error;
      return data;
    },
    onSuccess: () => setError(null),
    onError: (e) => setError(errorMessage(e)),
  });

  function submit() {
    if (modality === "tabular") {
      const inputs = parseNumberList(text);
      if (!inputs) return setError("Enter numbers separated by commas, e.g. 0.2, 1.5, -3.");
      predict.mutate({ inputs });
    } else if (modality === "seq2seq") {
      if (!text.trim()) return setError("Enter some text.");
      predict.mutate({ text });
    } else if (modality === "text") {
      if (!text.trim()) return setError("Enter some text.");
      predict.mutate({ text, ...(explainMethod ? { explain_method: explainMethod } : {}) });
    }
  }

  function onImage(file: File) {
    const reader = new FileReader();
    reader.onload = () =>
      predict.mutate({
        image_base64: stripDataUriPrefix(String(reader.result)),
        ...(explainMethod && modality === "image" ? { explain_method: explainMethod } : {}),
      });
    reader.onerror = () => setError("Could not read that file.");
    reader.readAsDataURL(file);
  }

  function onAudio(file: File) {
    const reader = new FileReader();
    reader.onload = () =>
      predict.mutate({ audio_base64: stripDataUriPrefix(String(reader.result)) });
    reader.onerror = () => setError("Could not read that file.");
    reader.readAsDataURL(file);
  }

  const result = predict.data;
  return (
    <div className="flex flex-col gap-2 border-t border-white/8 pt-3">
      <span className="text-xs font-medium text-fg-secondary">Prediction inspector</span>
      <div className="flex gap-2">
        {modality === "audio" ? (
          <>
            <Button
              variant="ghost"
              onClick={() => fileRef.current?.click()}
              disabled={predict.isPending}
            >
              Choose WAV clip…
            </Button>
            <span className="self-center text-xs text-fg-muted">
              PCM WAV, the format the model trained on
            </span>
            <input
              ref={fileRef}
              type="file"
              hidden
              accept=".wav,audio/wav,audio/x-wav"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onAudio(f);
                e.target.value = "";
              }}
            />
          </>
        ) : modality === "image" || modality === "regions" ? (
          <>
            <Button
              variant="ghost"
              onClick={() => fileRef.current?.click()}
              disabled={predict.isPending}
            >
              Choose image…
            </Button>
            {modality === "image" && <select
              value={explainMethod}
              onChange={(e) => setExplainMethod(e.target.value as typeof explainMethod)}
              aria-label="Explanation method"
              className="rounded-lg border border-white/10 bg-elevated px-2 text-xs text-fg-secondary"
            >
              <option value="grad_cam">Explain: Grad-CAM</option>
              <option value="grad_cam_pp">Explain: Grad-CAM++</option>
              <option value="saliency">Explain: Saliency</option>
              <option value="">No explanation</option>
            </select>}
            <input
              ref={fileRef}
              type="file"
              hidden
              accept="image/*"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImage(f);
                e.target.value = "";
              }}
            />
          </>
        ) : (
          <>
            <Input
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={
                modality === "text" || modality === "seq2seq" ? "Type a sentence" : "0.2, 1.5, -3"
              }
              onKeyDown={(e) => e.key === "Enter" && submit()}
            />
            {modality === "text" && (
              <select
                value={explainMethod}
                onChange={(e) => setExplainMethod(e.target.value as typeof explainMethod)}
                aria-label="Explanation method"
                className="rounded-lg border border-white/10 bg-elevated px-2 text-xs text-fg-secondary"
              >
                <option value="attention">Explain: Attention</option>
                <option value="">No explanation</option>
              </select>
            )}
            <Button onClick={submit} disabled={predict.isPending}>
              Inspect
            </Button>
          </>
        )}
      </div>
      <ErrorText>{error}</ErrorText>
      {result && (result.regions || result.boxes) && <RegionsView result={result} />}
      {result && !result.regions && !result.boxes && (
        <div className="flex flex-col gap-1">
          <span className="text-xs text-fg-secondary">
            {result.output_text != null ? "Answer" : "Predicted"}{" "}
            <strong className="text-fg">{String(result.predicted_class)}</strong> ·{" "}
            {(result.confidence * 100).toFixed(1)}% confident
          </span>
          {result.tokens && result.attention && (
            <TokenAttention tokens={result.tokens} weights={result.attention} />
          )}
          {(result.original_png ?? result.heatmap_png) && (
            <div className="my-1 grid w-40 grid-cols-2 gap-1.5">
              <div className="aspect-square">
                <PngImage src={result.original_png} alt="Uploaded sample" />
              </div>
              <div className="aspect-square">
                <PngImage src={result.heatmap_png} alt="Attribution heatmap for this prediction" />
              </div>
            </div>
          )}
          {result.probabilities.map((p, i) => (
            <div key={i} className="flex items-center gap-2">
              <span className="w-20 shrink-0 truncate font-mono text-[11px] text-fg-secondary">
                {result.classes?.[i] ?? `class ${i}`}
              </span>
              <div className="h-2.5 flex-1 overflow-hidden rounded bg-white/5">
                <div className="h-full rounded bg-primary/70" style={{ width: `${p * 100}%` }} />
              </div>
              <span className="w-12 shrink-0 text-right font-mono text-[11px] text-fg-muted">
                {(p * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
