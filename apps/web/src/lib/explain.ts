/** Explainability helpers (FR-11). Mirrors METHODS_BY_MODALITY in
 * studio_api/explain/worker.py so the UI only offers methods the worker accepts. */

export type Modality = "tabular" | "image" | "text" | "audio";

/** `schema_info.kind` of data whose models answer per region: masks or boxes. */
export const REGION_LAYOUTS = ["segmentation_masks", "detection_coco"];

export type ExplainMethod =
  | "permutation_importance"
  | "shap"
  | "grad_cam"
  | "grad_cam_pp"
  | "saliency"
  | "activation_maps"
  | "embedding_projection"
  | "attention";

export const METHOD_LABEL: Record<ExplainMethod, string> = {
  permutation_importance: "Permutation importance",
  shap: "SHAP",
  grad_cam: "Grad-CAM",
  grad_cam_pp: "Grad-CAM++",
  saliency: "Saliency",
  activation_maps: "Activation maps",
  embedding_projection: "Embedding map",
  attention: "Attention",
};

const METHODS: Record<Modality, ExplainMethod[]> = {
  tabular: ["permutation_importance", "shap", "embedding_projection"],
  image: ["grad_cam", "grad_cam_pp", "saliency", "activation_maps", "embedding_projection"],
  text: ["attention", "embedding_projection"],
  // R4.8: no explanation methods yet, but the prediction inspector runs.
  audio: [],
};

export function methodsFor(modality: Modality): ExplainMethod[] {
  return METHODS[modality];
}

/** Dataset modality the worker routes on. A dataset with no modality yet is
 * tabular, the worker's own default. Audio has no explanation methods but a
 * working prediction inspector; video and mixed datasets have neither, and
 * the worker refuses them (R4.8) — so the panel must say so rather than
 * offer tabular methods that can only fail. */
export function toModality(value: string | null | undefined): Modality | "unsupported" {
  if (value === "image" || value === "text" || value === "tabular" || value === "audio") {
    return value;
  }
  if (value === null || value === undefined) return "tabular";
  return "unsupported";
}

export type ImportanceRow = { feature: string; importance: number };
export type EmbeddingPoint = { x: number; y: number; label: string };
export type HeatSample = {
  true_class: string;
  predicted_class?: string;
  confidence?: number;
  original_png: string;
  heatmap_png?: string;
  layers?: { layer: string; heatmap_png: string }[];
};
export type AttentionHead = { head_index: number; attention: number[] };
export type AttentionLayerResult = {
  layer_index: number;
  heads: AttentionHead[];
  attention_mean: number[];
};
export type AttentionSample = {
  text: string;
  true_class: string;
  predicted_class: string;
  tokens: string[];
  /** The last layer's across-heads mean — the default, backward-compatible view. */
  attention: number[];
  /** Every layer's full per-head breakdown, newest worker results only. */
  layers?: AttentionLayerResult[];
};
export type ShapLocal = {
  row: number;
  contributions: { feature: string; contribution: number }[];
};

export type ExplanationResult = {
  method?: string;
  baseline_accuracy?: number;
  features?: ImportanceRow[];
  global_importance?: ImportanceRow[];
  local_explanations?: ShapLocal[];
  layer?: string;
  num_layers?: number;
  samples?: (HeatSample | AttentionSample)[];
  points?: EmbeddingPoint[];
};

/** Only data: PNG URIs produced by the worker are rendered as <img>. Anything
 * else (a tampered result row) is dropped rather than handed to the browser. */
export function safePngSrc(src: unknown): string | null {
  return typeof src === "string" && /^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(src)
    ? src
    : null;
}

/** Bar width as a % of the largest magnitude, floored so tiny values stay visible. */
export function barPercent(value: number, max: number): number {
  if (max <= 0) return 2;
  return Math.max(2, (Math.abs(value) / max) * 100);
}

/** Attention weights → 0..1 opacity, normalised to the strongest token. */
export function attentionOpacity(weights: number[]): number[] {
  const max = Math.max(...weights, 0);
  if (max <= 0) return weights.map(() => 0);
  return weights.map((w) => Math.min(1, Math.max(0, w / max)));
}

/** Scale embedding points into a [pad, size-pad] square; a degenerate axis
 * (all equal) is centred instead of dividing by zero. */
export function scalePoints(
  points: EmbeddingPoint[],
  size: number,
  pad = 12,
): { cx: number; cy: number; label: string }[] {
  if (points.length === 0) return [];
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const [minX, maxX] = [Math.min(...xs), Math.max(...xs)];
  const [minY, maxY] = [Math.min(...ys), Math.max(...ys)];
  const span = size - 2 * pad;
  const norm = (v: number, lo: number, hi: number) =>
    hi === lo ? size / 2 : pad + ((v - lo) / (hi - lo)) * span;
  return points.map((p) => ({
    cx: norm(p.x, minX, maxX),
    // SVG y grows downward; flip so larger y plots higher.
    cy: size - norm(p.y, minY, maxY),
    label: p.label,
  }));
}

/** Parse the tabular inspector's input: "1.5, 2, -3" or a JSON array. */
export function parseNumberList(raw: string): number[] | null {
  const trimmed = raw.trim().replace(/^\[|\]$/g, "");
  if (!trimmed) return null;
  const parts = trimmed.split(/[\s,]+/).filter(Boolean);
  const nums = parts.map(Number);
  return nums.every((n) => Number.isFinite(n)) ? nums : null;
}

/** File → raw base64 (no data: prefix), which is what predict-sample expects. */
export function stripDataUriPrefix(dataUri: string): string {
  const comma = dataUri.indexOf(",");
  return comma === -1 ? dataUri : dataUri.slice(comma + 1);
}
