/** Compute and memory estimates for the model builder's footer (FR-5.5,
 * docs/07-ui-ux-spec.md §4.3): FLOPs per sample and a rough training VRAM figure.
 *
 * These are analytic estimates from layer shapes, in the spirit of thop/fvcore:
 * a multiply-accumulate counts as 2 FLOPs, cheap element-wise work is included
 * where it is not negligible, and framework overhead (CUDA context, allocator
 * fragmentation, cuDNN workspaces) is not. Treat them as "the right order of
 * magnitude", which is what you need to compare architectures and pick a batch size. */

import { BACKBONE_LAYER_TYPE, BACKBONES, rolesOf, type IrNode, type ModelIr, type ShapeResult } from "./ir";

const numel = (shape: readonly number[]) => shape.reduce((a, b) => a * b, 1);

function pair(value: unknown, fallback: number): [number, number] {
  if (Array.isArray(value)) return [Number(value[0] ?? fallback), Number(value[1] ?? value[0] ?? fallback)];
  const n = typeof value === "number" ? value : fallback;
  return [n, n];
}

const num = (v: unknown, fallback: number): number => (typeof v === "number" ? v : fallback);

/** Forward-pass FLOPs for one sample through one layer. */
export function nodeFlops(node: IrNode, inShape: readonly number[], outShape: readonly number[]): number {
  const p = node.params;
  const outN = numel(outShape);

  switch (node.type) {
    case "Linear": {
      const bias = p.bias === false ? 0 : num(p.out_features, 0);
      const positions = numel(outShape.slice(0, -1)); // 1 for a flat input
      return positions * (2 * num(p.in_features, 0) * num(p.out_features, 0) + bias);
    }
    case "Conv1d": {
      const kernel = num(p.kernel_size, 1);
      const macs = num(p.out_channels, 0) * num(p.in_channels, 0) * kernel * (outShape[1] ?? 1);
      return 2 * macs + (p.bias === false ? 0 : outN);
    }
    case "Conv2d": {
      const [kh, kw] = pair(p.kernel_size, 1);
      const macs = num(p.out_channels, 0) * num(p.in_channels, 0) * kh * kw * (outShape[1] ?? 1) * (outShape[2] ?? 1);
      return 2 * macs + (p.bias === false ? 0 : outN);
    }
    case "ConvTranspose2d": {
      // Same weight-usage count as a regular conv (in * out * kh * kw multiplies
      // per output position), just scattered across inputs instead of gathered.
      const [kh, kw] = pair(p.kernel_size, 1);
      const macs = num(p.in_channels, 0) * num(p.out_channels, 0) * kh * kw * (outShape[1] ?? 1) * (outShape[2] ?? 1);
      return 2 * macs + (p.bias === false ? 0 : outN);
    }
    case "BatchNorm1d":
    case "BatchNorm2d":
    case "LayerNorm":
    case "GroupNorm":
      return 2 * outN;
    case "ReLU":
    case "LeakyReLU":
      return outN;
    case "GELU":
    case "SiLU":
    case "Sigmoid":
    case "Tanh":
      return 4 * outN;
    case "Softmax":
      return 5 * outN;
    case "MaxPool2d": {
      const [kh, kw] = pair(p.kernel_size, 1);
      return (kh * kw - 1) * outN;
    }
    case "AvgPool2d": {
      const [kh, kw] = pair(p.kernel_size, 1);
      return kh * kw * outN;
    }
    case "AdaptiveAvgPool2d":
      return numel(inShape);
    case "Upsample":
      // Order-of-magnitude: one read per output element (exact for "nearest",
      // an underestimate by a small constant factor for "bilinear").
      return outN;
    case "LSTM":
    case "GRU": {
      const seq = inShape[0] ?? 1;
      const gates = node.type === "LSTM" ? 4 : 3;
      const hidden = num(p.hidden_size, 0);
      const layers = num(p.num_layers, 1);
      const dirs = p.bidirectional === true ? 2 : 1;
      let total = 0;
      let layerInput = inShape[1] ?? 0;
      for (let l = 0; l < layers; l++) {
        total += dirs * seq * gates * 2 * hidden * (layerInput + hidden);
        layerInput = hidden * dirs;
      }
      return total;
    }
    case "MultiheadAttention": {
      const [s, e] = [inShape[0] ?? 1, inShape[1] ?? 0];
      return 8 * s * e * e + 4 * s * s * e; // 4 projections + scores + weighted sum
    }
    case "TransformerEncoderLayer": {
      const [s, d] = [inShape[0] ?? 1, inShape[1] ?? 0];
      const ff = num(p.dim_feedforward, 2048);
      return 8 * s * d * d + 4 * s * s * d + 4 * s * d * ff + 4 * s * d;
    }
    case BACKBONE_LAYER_TYPE:
      return (BACKBONES[String(p.name)]?.flopsPerPixel ?? 0) * numel(inShape.slice(1));
    // Flatten, Dropout (inference), Embedding (a lookup), Identity and Slice do
    // no arithmetic.
    default:
      return 0;
  }
}

/** Masked self-attention and feed-forward on the target as for an encoder
 *  layer, plus cross-attention to the memory and a third norm. */
function decoderFlops(node: IrNode, [t, d]: readonly number[], [s]: readonly number[]): number {
  const ff = num(node.params.dim_feedforward, 2048);
  const selfAttention = 8 * t * d * d + 4 * t * t * d;
  const crossAttention = 4 * t * d * d + 4 * s * d * d + 4 * t * s * d;
  return selfAttention + crossAttention + 4 * t * d * ff + 6 * t * d;
}

export type NodeCost = { id: string; type: string; flops: number };

export type CostOptions = {
  batch?: number;
  optimizer?: "adam" | "sgd";
};

export type CostEstimate = {
  perNode: NodeCost[];
  flopsPerSample: number;
  /** Forward + backward: the backward pass costs about twice the forward. A
   *  frozen backbone has no backward pass. */
  trainFlopsPerSample: number;
  paramBytes: number;
  /** Activations kept for the backward pass at this batch size. */
  activationBytes: number;
  /** Weights + gradients + optimizer state + activations. A frozen backbone
   *  needs only its weights. */
  trainingBytes: number;
  /** Weights + the largest layer's input and output for one batch. */
  inferenceBytes: number;
  batch: number;
};

const BYTES = 4; // float32
/** Extra copies of the parameters: gradients, plus the optimizer's state. */
const OPTIMIZER_COPIES = { adam: 3, sgd: 2 } as const; // grad + (2 moments | 1 momentum)

/** Estimate cost from an already-inferred shape report. Stops at the first
 * shape error, like the report itself, so a half-broken graph still gets numbers
 * for the layers that resolve. */
export function estimateCost(ir: ModelIr, shapes: ShapeResult, opts: CostOptions = {}): CostEstimate {
  const batch = Math.max(1, Math.floor(opts.batch ?? 32));
  const copies = OPTIMIZER_COPIES[opts.optimizer ?? "adam"];

  const perNode: NodeCost[] = [];
  const outOf = new Map<string, number[]>();
  let activationValues = numel(ir.input_shape); // the input batch is kept too
  let widest = 0;
  let frozenFlops = 0;
  let frozenParams = 0;
  for (const resolved of shapes.nodes) {
    const node = ir.nodes.find((n) => n.id === resolved.id);
    if (!node) break;
    // An unknown shape (a Custom node, R4.6, or a layer not connected yet) has
    // no cost, and neither has what reads it. Other branches still count;
    // `complete` on the shape result tells the UI the totals are partial.
    if (resolved.output_shape === null) continue;
    // A merge reads several branches; no inputs means the model input.
    const read = node.inputs.map((i) => outOf.get(i) ?? ir.input_shape);
    const inShapes = read.length ? read : [ir.input_shape];
    const out = resolved.output_shape;
    // Add is an elementwise sum; Concat only copies (as in studio_ir/cost.py).
    const flops = rolesOf(node.type)
      ? decoderFlops(node, inShapes[0], inShapes[1])
      : node.type === "Add"
        ? (inShapes.length - 1) * numel(out)
        : nodeFlops(node, inShapes[0], out);
    perNode.push({ id: node.id, type: node.type, flops });
    activationValues += numel(out);
    if (node.type === BACKBONE_LAYER_TYPE) {
      if (node.params.trainable) {
        activationValues +=
          (BACKBONES[String(node.params.name)]?.activationsPerPixel ?? 0) * numel(inShapes[0].slice(1));
      } else {
        frozenFlops += flops;
        frozenParams += resolved.param_count ?? 0;
      }
    }
    widest = Math.max(widest, inShapes.reduce((sum, s) => sum + numel(s), numel(out)));
    outOf.set(node.id, out);
  }

  const flopsPerSample = perNode.reduce((s, n) => s + n.flops, 0);
  const paramBytes = shapes.total_params * BYTES;
  const activationBytes = batch * activationValues * BYTES;
  return {
    perNode,
    flopsPerSample,
    trainFlopsPerSample: flopsPerSample * 3 - frozenFlops * 2,
    paramBytes,
    activationBytes,
    trainingBytes:
      paramBytes + (shapes.total_params - frozenParams) * BYTES * copies + activationBytes,
    inferenceBytes: paramBytes + batch * widest * BYTES,
    batch,
  };
}

/** "1.23 MFLOPs", "45.6 GFLOPs". */
export function formatFlops(n: number): string {
  const units = ["FLOPs", "KFLOPs", "MFLOPs", "GFLOPs", "TFLOPs"];
  let value = n;
  let i = 0;
  while (value >= 1000 && i < units.length - 1) {
    value /= 1000;
    i++;
  }
  return `${i === 0 ? Math.round(value) : Number(value.toPrecision(3))} ${units[i]}`;
}

/** "512 B", "3.4 KB", "1.2 GB" (powers of 1024, as GPU tools report them). */
export function formatBytes(n: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = n;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i++;
  }
  return `${i === 0 ? Math.round(value) : Number(value.toPrecision(3))} ${units[i]}`;
}
