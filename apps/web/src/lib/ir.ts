/** Client-side model IR (FR-5.2, FR-5.5): the layer catalog, shape inference and
 * graph edits behind the visual builder.
 *
 * Shape/param rules mirror packages/ir/src/studio_ir/shapes.py and the layer
 * set in schema.py so the canvas can flag problems live. The server stays
 * authoritative — it re-validates on every save. */

/** `string` is here for the opaque Custom node's `class_name` (R4.6),
 *  which the IR genuinely carries. No ParamKind renders a string editor
 *  yet, so no param editor offers one — the same documented gap that
 *  leaves Upsample's `mode` out of the editable params. */
export type ParamValue = number | boolean | number[] | string;
export type Params = Record<string, ParamValue>;

export type IrNode = { id: string; type: string; params: Params; inputs: string[] };
export type ModelIr = {
  name: string;
  input_shape: number[];
  nodes: IrNode[];
  output: string;
};

export type ParamKind = "int" | "float" | "bool" | "size";
export type ParamDef = { name: string; kind: ParamKind; required: boolean };
export type LayerDef = { type: string; group: LayerGroup; params: ParamDef[] };
export type LayerGroup = "Linear" | "Convolution" | "Normalization" | "Activation" | "Pooling" | "Sequence";

const req = (name: string, kind: ParamKind): ParamDef => ({ name, kind, required: true });
const opt = (name: string, kind: ParamKind): ParamDef => ({ name, kind, required: false });

export const LAYERS: LayerDef[] = [
  { type: "Linear", group: "Linear", params: [req("in_features", "int"), req("out_features", "int"), opt("bias", "bool")] },
  { type: "Flatten", group: "Linear", params: [opt("start_dim", "int")] },
  { type: "Dropout", group: "Linear", params: [opt("p", "float")] },
  { type: "Embedding", group: "Linear", params: [req("num_embeddings", "int"), req("embedding_dim", "int")] },
  {
    type: "Conv1d",
    group: "Convolution",
    params: [
      req("in_channels", "int"),
      req("out_channels", "int"),
      req("kernel_size", "int"),
      opt("stride", "int"),
      opt("padding", "int"),
      opt("bias", "bool"),
    ],
  },
  {
    type: "Conv2d",
    group: "Convolution",
    params: [
      req("in_channels", "int"),
      req("out_channels", "int"),
      req("kernel_size", "size"),
      opt("stride", "size"),
      opt("padding", "size"),
      opt("bias", "bool"),
    ],
  },
  {
    type: "ConvTranspose2d",
    group: "Convolution",
    params: [
      req("in_channels", "int"),
      req("out_channels", "int"),
      req("kernel_size", "size"),
      opt("stride", "size"),
      opt("padding", "size"),
      opt("output_padding", "size"),
      opt("bias", "bool"),
    ],
  },
  { type: "BatchNorm2d", group: "Normalization", params: [req("num_features", "int")] },
  { type: "BatchNorm1d", group: "Normalization", params: [req("num_features", "int")] },
  { type: "LayerNorm", group: "Normalization", params: [req("normalized_shape", "int")] },
  { type: "GroupNorm", group: "Normalization", params: [req("num_groups", "int"), req("num_channels", "int"), opt("affine", "bool")] },
  { type: "ReLU", group: "Activation", params: [] },
  { type: "Identity", group: "Activation", params: [] },
  { type: "LeakyReLU", group: "Activation", params: [opt("negative_slope", "float")] },
  { type: "GELU", group: "Activation", params: [] },
  { type: "SiLU", group: "Activation", params: [] },
  { type: "Sigmoid", group: "Activation", params: [] },
  { type: "Tanh", group: "Activation", params: [] },
  { type: "Softmax", group: "Activation", params: [opt("dim", "int")] },
  { type: "MaxPool2d", group: "Pooling", params: [req("kernel_size", "size"), opt("stride", "size"), opt("padding", "size")] },
  { type: "AvgPool2d", group: "Pooling", params: [req("kernel_size", "size"), opt("stride", "size"), opt("padding", "size")] },
  { type: "AdaptiveAvgPool2d", group: "Pooling", params: [req("output_size", "size")] },
  // `mode` (e.g. "nearest"/"bilinear") is a string enum the editor has no
  // ParamKind for yet, so it's left out of the editable params here; it
  // stays a valid optional param server-side and simply defaults there.
  { type: "Upsample", group: "Pooling", params: [req("scale_factor", "size")] },
  {
    type: "LSTM",
    group: "Sequence",
    params: [req("input_size", "int"), req("hidden_size", "int"), opt("num_layers", "int"), opt("bidirectional", "bool")],
  },
  {
    type: "GRU",
    group: "Sequence",
    params: [req("input_size", "int"), req("hidden_size", "int"), opt("num_layers", "int"), opt("bidirectional", "bool")],
  },
  { type: "MultiheadAttention", group: "Sequence", params: [req("embed_dim", "int"), req("num_heads", "int"), opt("dropout", "float")] },
  {
    type: "TransformerEncoderLayer",
    group: "Sequence",
    params: [req("d_model", "int"), req("nhead", "int"), opt("dim_feedforward", "int"), opt("dropout", "float")],
  },
];

export const LAYER_GROUPS: LayerGroup[] = [
  "Linear",
  "Convolution",
  "Normalization",
  "Activation",
  "Pooling",
  "Sequence",
];

export function layerDef(type: string): LayerDef | undefined {
  return LAYERS.find((l) => l.type === type);
}

// ── Shape inference ────────────────────────────────────────────────────────

export type NodeShape = {
  id: string;
  type: string;
  /** null means genuinely unknown, which happens from an opaque Custom node
   *  onward (R4.6, FR-5.4) — not a failure, and not a placeholder shape. */
  output_shape: number[] | null;
  param_count: number | null;
};

export type ShapeResult = {
  nodes: NodeShape[];
  /** First failing node: its id and the same explanation the server gives. */
  error: { nodeId: string; message: string } | null;
  /** The sum of the *known* parameter counts, which is why `complete` travels
   *  with it: a total that omits an opaque block's weights must not be shown
   *  as the model's parameter count. */
  total_params: number;
  output_shape: number[] | null;
  complete: boolean;
};

/** The opaque custom-module node (R4.6, FR-5.4). Mirrors
 *  studio_ir.schema.CUSTOM_LAYER_TYPE. Deliberately absent from LAYERS: the
 *  builder can draw one that came from parsing a model's source, but has no
 *  business offering to insert one, since it cannot supply an implementation. */
export const CUSTOM_LAYER_TYPE = "Custom";

export function customClassName(node: IrNode): string {
  const name = node.params["class_name"];
  return typeof name === "string" && name.length > 0 ? name : "custom module";
}

class ShapeError extends Error {}

function pair(value: unknown): [number, number] {
  if (Array.isArray(value)) return [Number(value[0]), Number(value[1] ?? value[0])];
  return [Number(value), Number(value)];
}

function convOut(size: number, kernel: number, stride: number, padding: number): number {
  const out = Math.floor((size + 2 * padding - kernel) / stride) + 1;
  if (out <= 0) {
    throw new ShapeError(
      `Spatial size ${size} collapses to ${out} with kernel=${kernel}, stride=${stride}, padding=${padding} — the input is too small.`,
    );
  }
  return out;
}

function convTransposeOut(size: number, kernel: number, stride: number, padding: number, outputPadding: number): number {
  const out = (size - 1) * stride - 2 * padding + kernel + outputPadding;
  if (out <= 0) {
    throw new ShapeError(
      `Spatial size ${size} collapses to ${out} with kernel=${kernel}, stride=${stride}, padding=${padding}, output_padding=${outputPadding}.`,
    );
  }
  return out;
}

const num = (v: ParamValue | undefined, fallback: number): number =>
  typeof v === "number" ? v : fallback;

function inferNode(node: IrNode, shape: number[]): { shape: number[]; params: number } {
  const t = node.type;
  const p = node.params;
  const id = node.id;
  const fmt = (s: number[]) => `[${s.join(", ")}]`;
  const flag = (name: string, dflt: boolean) => (typeof p[name] === "boolean" ? (p[name] as boolean) : dflt);

  switch (t) {
    case "Linear": {
      if (shape.length !== 1) {
        throw new ShapeError(`${id}: Linear expects a flat input (F,), got ${fmt(shape)}. Add a Flatten layer first.`);
      }
      if (shape[0] !== p.in_features) {
        throw new ShapeError(`${id}: Linear in_features=${p.in_features} but the incoming feature size is ${shape[0]}.`);
      }
      const inF = num(p.in_features, 0);
      const outF = num(p.out_features, 0);
      return { shape: [outF], params: inF * outF + (flag("bias", true) ? outF : 0) };
    }
    case "Conv1d": {
      if (shape.length !== 2) throw new ShapeError(`${id}: Conv1d expects (C, L), got ${fmt(shape)}.`);
      const [c, length] = shape;
      if (c !== p.in_channels) {
        throw new ShapeError(`${id}: Conv1d in_channels=${p.in_channels} but the incoming tensor has ${c} channels.`);
      }
      const kernel = num(p.kernel_size, 0);
      const stride = num(p.stride, 1);
      const padding = num(p.padding, 0);
      const outC = num(p.out_channels, 0);
      return {
        shape: [outC, convOut(length, kernel, stride, padding)],
        params: outC * (c * kernel) + (flag("bias", true) ? outC : 0),
      };
    }
    case "Conv2d": {
      if (shape.length !== 3) throw new ShapeError(`${id}: Conv2d expects (C, H, W), got ${fmt(shape)}.`);
      const [c, h, w] = shape;
      if (c !== p.in_channels) {
        throw new ShapeError(`${id}: Conv2d in_channels=${p.in_channels} but the incoming tensor has ${c} channels.`);
      }
      const [kh, kw] = pair(p.kernel_size);
      const [sh, sw] = pair(p.stride ?? 1);
      const [ph, pw] = pair(p.padding ?? 0);
      const outC = num(p.out_channels, 0);
      return {
        shape: [outC, convOut(h, kh, sh, ph), convOut(w, kw, sw, pw)],
        params: outC * (c * kh * kw) + (flag("bias", true) ? outC : 0),
      };
    }
    case "ConvTranspose2d": {
      if (shape.length !== 3) throw new ShapeError(`${id}: ConvTranspose2d expects (C, H, W), got ${fmt(shape)}.`);
      const [c, h, w] = shape;
      if (c !== p.in_channels) {
        throw new ShapeError(`${id}: ConvTranspose2d in_channels=${p.in_channels} but the incoming tensor has ${c} channels.`);
      }
      const [kh, kw] = pair(p.kernel_size);
      const [sh, sw] = pair(p.stride ?? 1);
      const [ph, pw] = pair(p.padding ?? 0);
      const [oph, opw] = pair(p.output_padding ?? 0);
      const outC = num(p.out_channels, 0);
      return {
        shape: [outC, convTransposeOut(h, kh, sh, ph, oph), convTransposeOut(w, kw, sw, pw, opw)],
        params: c * outC * kh * kw + (flag("bias", true) ? outC : 0),
      };
    }
    case "BatchNorm2d":
    case "BatchNorm1d": {
      const rank = t === "BatchNorm2d" ? 3 : 1;
      if (shape.length !== rank || shape[0] !== p.num_features) {
        throw new ShapeError(`${id}: ${t} num_features=${p.num_features} does not match incoming shape ${fmt(shape)}.`);
      }
      return { shape, params: 2 * num(p.num_features, 0) };
    }
    case "GroupNorm": {
      if (shape.length !== 3 || shape[0] !== p.num_channels) {
        throw new ShapeError(
          `${id}: GroupNorm num_channels=${p.num_channels} does not match incoming shape ${fmt(shape)} (expects (C, H, W)).`,
        );
      }
      const numGroups = num(p.num_groups, 1);
      const numChannels = num(p.num_channels, 0);
      if (numChannels % numGroups !== 0) {
        throw new ShapeError(`${id}: GroupNorm num_channels=${numChannels} must be divisible by num_groups=${numGroups}.`);
      }
      return { shape, params: flag("affine", true) ? 2 * numChannels : 0 };
    }
    case "LayerNorm": {
      const ns = p.normalized_shape;
      const n = Array.isArray(ns) ? ns[0] : num(ns, 0);
      if (shape[shape.length - 1] !== n) {
        throw new ShapeError(`${id}: LayerNorm normalized_shape=${n} does not match the last dimension of ${fmt(shape)}.`);
      }
      return { shape, params: 2 * n };
    }
    case "ReLU":
    case "LeakyReLU":
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
    case "Softmax":
    case "Dropout":
    case "Identity":
      return { shape, params: 0 };
    case "MaxPool2d":
    case "AvgPool2d": {
      if (shape.length !== 3) throw new ShapeError(`${id}: ${t} expects (C, H, W), got ${fmt(shape)}.`);
      const [c, h, w] = shape;
      const [kh, kw] = pair(p.kernel_size);
      const [sh, sw] = pair(p.stride ?? p.kernel_size);
      const [ph, pw] = pair(p.padding ?? 0);
      return { shape: [c, convOut(h, kh, sh, ph), convOut(w, kw, sw, pw)], params: 0 };
    }
    case "AdaptiveAvgPool2d": {
      if (shape.length !== 3) throw new ShapeError(`${id}: AdaptiveAvgPool2d expects (C, H, W).`);
      const [oh, ow] = pair(p.output_size);
      return { shape: [shape[0], oh, ow], params: 0 };
    }
    case "Upsample": {
      if (shape.length !== 3) throw new ShapeError(`${id}: Upsample expects (C, H, W), got ${fmt(shape)}.`);
      const [c, h, w] = shape;
      const [sh, sw] = pair(p.scale_factor);
      return { shape: [c, h * sh, w * sw], params: 0 };
    }
    case "Flatten": {
      if (num(p.start_dim, 1) !== 1) throw new ShapeError(`${id}: only start_dim=1 is supported in v1.`);
      return { shape: [shape.reduce((a, b) => a * b, 1)], params: 0 };
    }
    case "Embedding": {
      if (shape.length !== 1) throw new ShapeError(`${id}: Embedding expects (seq_len,), got ${fmt(shape)}.`);
      const dim = num(p.embedding_dim, 0);
      return { shape: [shape[0], dim], params: num(p.num_embeddings, 0) * dim };
    }
    case "LSTM":
    case "GRU": {
      if (shape.length !== 2) throw new ShapeError(`${id}: ${t} expects (seq_len, input_size), got ${fmt(shape)}.`);
      const inputSize = shape[1];
      if (inputSize !== p.input_size) {
        throw new ShapeError(`${id}: ${t} input_size=${p.input_size} but the incoming feature size is ${inputSize}.`);
      }
      const hidden = num(p.hidden_size, 0);
      const layers = num(p.num_layers, 1);
      const directions = flag("bidirectional", false) ? 2 : 1;
      const gates = t === "LSTM" ? 4 : 3;
      let params = 0;
      let layerInput = inputSize;
      for (let l = 0; l < layers; l++) {
        for (let d = 0; d < directions; d++) params += gates * hidden * (layerInput + hidden + 2);
        layerInput = hidden * directions;
      }
      return { shape: [hidden * directions], params };
    }
    case "MultiheadAttention": {
      if (shape.length !== 2) {
        throw new ShapeError(`${id}: MultiheadAttention expects (seq_len, embed_dim), got ${fmt(shape)}.`);
      }
      const embed = shape[1];
      if (embed !== p.embed_dim) {
        throw new ShapeError(`${id}: MultiheadAttention embed_dim=${p.embed_dim} but the incoming feature size is ${embed}.`);
      }
      if (!num(p.num_heads, 0) || embed % num(p.num_heads, 0) !== 0) {
        throw new ShapeError(`${id}: embed_dim=${embed} must be divisible by num_heads=${p.num_heads}.`);
      }
      return { shape: [shape[0], embed], params: 4 * embed * embed + 4 * embed };
    }
    case "TransformerEncoderLayer": {
      if (shape.length !== 2) {
        throw new ShapeError(`${id}: TransformerEncoderLayer expects (seq_len, d_model), got ${fmt(shape)}.`);
      }
      const d = shape[1];
      if (d !== p.d_model) {
        throw new ShapeError(`${id}: TransformerEncoderLayer d_model=${p.d_model} but the incoming feature size is ${d}.`);
      }
      if (!num(p.nhead, 0) || d % num(p.nhead, 0) !== 0) {
        throw new ShapeError(`${id}: d_model=${d} must be divisible by nhead=${p.nhead}.`);
      }
      const ff = num(p.dim_feedforward, 2048);
      const attn = 4 * d * d + 4 * d;
      const feed = d * ff + ff + (ff * d + d);
      return { shape: [shape[0], d], params: attn + feed + 2 * (2 * d) };
    }
    default:
      throw new ShapeError(`No shape rule for layer type ${t}.`);
  }
}

/** Walk the chain, stopping at the first node whose shapes don't line up.
 *
 *  An opaque Custom node is not such a stop: its output shape is unknown,
 *  which is a different thing from invalid, and reporting it as a shape
 *  error would tell the user their model is broken when it runs perfectly
 *  well. Inference cannot resume afterwards either — the next node's input
 *  is genuinely unknowable — so unknown-ness propagates to the end. */
export function inferShapes(ir: ModelIr): ShapeResult {
  let shape: number[] | null = [...ir.input_shape];
  const nodes: NodeShape[] = [];
  let total = 0;
  for (const node of ir.nodes) {
    if (node.type === CUSTOM_LAYER_TYPE || shape === null) {
      shape = null;
      nodes.push({ id: node.id, type: node.type, output_shape: null, param_count: null });
      continue;
    }
    try {
      const out = inferNode(node, shape);
      shape = out.shape;
      total += out.params;
      nodes.push({ id: node.id, type: node.type, output_shape: shape, param_count: out.params });
    } catch (e) {
      if (!(e instanceof ShapeError)) throw e;
      return {
        nodes,
        error: { nodeId: node.id, message: e.message },
        total_params: total,
        output_shape: shape,
        complete: false,
      };
    }
  }
  return {
    nodes,
    error: null,
    total_params: total,
    output_shape: shape,
    complete: nodes.every((n) => n.output_shape !== null),
  };
}

// ── Graph edits (v1 graphs are a sequential chain) ─────────────────────────

/** Re-derive `inputs` and `output` so the chain is always valid structurally. */
export function relink(ir: ModelIr): ModelIr {
  const nodes = ir.nodes.map((n, i) => ({ ...n, inputs: i === 0 ? [] : [ir.nodes[i - 1].id] }));
  return { ...ir, nodes, output: nodes.length ? nodes[nodes.length - 1].id : "" };
}

/** A lowercase-identifier id unique within the graph: conv2d → conv2d_1, conv2d_2… */
export function nextNodeId(type: string, existing: string[]): string {
  const base = type.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
  const taken = new Set(existing);
  let n = 1;
  while (taken.has(`${base}_${n}`)) n++;
  return `${base}_${n}`;
}

/** Sensible starting params for a new layer, wired to what flows into it. */
export function defaultParams(type: string, incoming: number[]): Params {
  const last = incoming[incoming.length - 1] ?? 1;
  const first = incoming[0] ?? 1;
  switch (type) {
    case "Linear":
      return { in_features: incoming.length === 1 ? first : 1, out_features: 64 };
    case "Conv1d":
      return { in_channels: incoming.length === 2 ? first : 1, out_channels: 32, kernel_size: 3, padding: 1 };
    case "Conv2d":
      return { in_channels: incoming.length === 3 ? first : 3, out_channels: 32, kernel_size: 3, padding: 1 };
    case "ConvTranspose2d":
      return { in_channels: incoming.length === 3 ? first : 3, out_channels: 32, kernel_size: 3, stride: 2, padding: 1 };
    case "BatchNorm2d":
    case "BatchNorm1d":
      return { num_features: first };
    case "LayerNorm":
      return { normalized_shape: last };
    case "GroupNorm":
      return { num_groups: 1, num_channels: first };
    case "Upsample":
      return { scale_factor: 2 };
    case "LeakyReLU":
      return { negative_slope: 0.01 };
    case "Softmax":
      return { dim: -1 };
    case "Dropout":
      return { p: 0.5 };
    case "MaxPool2d":
    case "AvgPool2d":
      return { kernel_size: 2 };
    case "AdaptiveAvgPool2d":
      return { output_size: 1 };
    case "Embedding":
      return { num_embeddings: 1000, embedding_dim: 64 };
    case "LSTM":
    case "GRU":
      return { input_size: last, hidden_size: 64 };
    case "MultiheadAttention":
      return { embed_dim: last, num_heads: 1 };
    case "TransformerEncoderLayer":
      return { d_model: last, nhead: 1, dim_feedforward: 256 };
    default:
      return {};
  }
}

/** Insert a layer after `afterId` (or at the end), with params seeded from the
 * shape flowing into that position. */
export function insertLayer(ir: ModelIr, type: string, afterId: string | null): { ir: ModelIr; id: string } {
  const at = afterId === null ? ir.nodes.length : ir.nodes.findIndex((n) => n.id === afterId) + 1;
  const before = { ...ir, nodes: ir.nodes.slice(0, at) };
  const shapes = inferShapes(before);
  const incoming = shapes.error
    ? ir.input_shape
    : (shapes.nodes[shapes.nodes.length - 1]?.output_shape ?? ir.input_shape);
  const id = nextNodeId(type, ir.nodes.map((n) => n.id));
  const node: IrNode = { id, type, params: defaultParams(type, incoming), inputs: [] };
  const nodes = [...ir.nodes.slice(0, at), node, ...ir.nodes.slice(at)];
  return { ir: relink({ ...ir, nodes }), id };
}

export function removeLayer(ir: ModelIr, id: string): ModelIr {
  return relink({ ...ir, nodes: ir.nodes.filter((n) => n.id !== id) });
}

export function moveLayer(ir: ModelIr, id: string, delta: -1 | 1): ModelIr {
  const i = ir.nodes.findIndex((n) => n.id === id);
  const j = i + delta;
  if (i < 0 || j < 0 || j >= ir.nodes.length) return ir;
  const nodes = [...ir.nodes];
  [nodes[i], nodes[j]] = [nodes[j], nodes[i]];
  return relink({ ...ir, nodes });
}

export function setParam(ir: ModelIr, id: string, name: string, value: ParamValue | undefined): ModelIr {
  return {
    ...ir,
    nodes: ir.nodes.map((n) => {
      if (n.id !== id) return n;
      const params = { ...n.params };
      if (value === undefined) delete params[name];
      else params[name] = value;
      return { ...n, params };
    }),
  };
}

/** Rename a node id; the chain is relinked so `inputs`/`output` follow. */
export function renameLayer(ir: ModelIr, id: string, next: string): ModelIr {
  return relink({ ...ir, nodes: ir.nodes.map((n) => (n.id === id ? { ...n, id: next } : n)) });
}

const PYTHON_KEYWORDS = new Set([
  "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
  "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in",
  "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
]);

/** Structural problems the server would reject, phrased for the user. */
export function structureProblems(ir: ModelIr): string[] {
  const problems: string[] = [];
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(ir.name)) {
    problems.push("Model name must be a valid identifier (letters, digits, underscores).");
  }
  if (ir.input_shape.length < 1 || ir.input_shape.length > 4 || ir.input_shape.some((d) => !Number.isInteger(d) || d < 1)) {
    problems.push("Input shape needs 1–4 positive whole numbers.");
  }
  if (ir.nodes.length === 0) problems.push("Add at least one layer.");
  if (ir.nodes.some((n) => n.type === CUSTOM_LAYER_TYPE)) {
    // Reported here so the builder disables saving with a reason, rather
    // than letting the user arrange layers and then collect a 422: the
    // server refuses to generate code it cannot write the body of.
    problems.push(
      "This model contains a custom module the IR cannot describe, so it cannot be " +
        "saved from the builder. Edit the model's source directly.",
    );
  }
  const seen = new Set<string>();
  for (const n of ir.nodes) {
    if (!/^[a-z_][a-z0-9_]*$/.test(n.id) || PYTHON_KEYWORDS.has(n.id) || n.id.length > 64) {
      problems.push(`Layer id "${n.id}" must be a lowercase identifier (it becomes an attribute).`);
    }
    if (seen.has(n.id)) problems.push(`Duplicate layer id "${n.id}".`);
    seen.add(n.id);
    const def = layerDef(n.type);
    for (const d of def?.params ?? []) {
      if (d.required && n.params[d.name] === undefined) {
        problems.push(`${n.id}: ${d.name} is required.`);
      }
    }
  }
  return problems;
}

// ── Param text <-> value (editor inputs) ───────────────────────────────────

/** "3" → 3, "3, 5" → [3, 5]; null when it isn't 1–2 positive numbers. */
export function parseSize(text: string): number | number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean).map(Number);
  if (parts.length < 1 || parts.length > 2 || !parts.every((n) => Number.isInteger(n) && n >= 0)) return null;
  return parts.length === 1 ? parts[0] : parts;
}

export function formatParam(value: ParamValue | undefined): string {
  if (value === undefined) return "";
  if (Array.isArray(value)) return value.join(", ");
  return String(value);
}

export function irFromJson(raw: unknown): ModelIr | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Partial<ModelIr>;
  if (typeof r.name !== "string" || !Array.isArray(r.input_shape) || !Array.isArray(r.nodes)) return null;
  return {
    name: r.name,
    input_shape: r.input_shape.map(Number),
    nodes: r.nodes.map((n) => ({
      id: String(n.id),
      type: String(n.type),
      params: (n.params ?? {}) as Params,
      inputs: (n.inputs ?? []) as string[],
    })),
    output: String(r.output ?? ""),
  };
}
