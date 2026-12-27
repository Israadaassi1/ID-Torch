/** Compute and memory estimates for the model builder's footer (FR-5.5,
 * docs/07-ui-ux-spec.md §4.3): FLOPs per sample and a rough training VRAM figure.
 *
 * These are analytic estimates from layer shapes, in the spirit of thop/fvcore:
 * a multiply-accumulate counts as 2 FLOPs, cheap element-wise work is included
 * where it is not negligible, and framework overhead (CUDA context, allocator
 * fragmentation, cuDNN workspaces) is not. Treat them as "the right order of
 * magnitude", which is what you need to compare architectures and pick a batch size. */

import type { IrNode, ModelIr, ShapeResult } from "./ir";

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
      return 2 * num(p.in_features, 0) * num(p.out_features, 0) + bias;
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
    // Flatten, Dropout (inference), Embedding (a lookup) and Identity do no
    // arithmetic.
    default:
      return 0;
  }
}

export type NodeCost = { id: string; type: string; flops: number };

export type CostOptions = {
  batch?: number;
  optimizer?: "adam" | "sgd";
};

export type CostEstimate = {
  perNode: NodeCost[];
  flopsPerSample: number;
  /** Forward + backward: the backward pass costs about twice the forward. */
  trainFlopsPerSample: number;
  paramBytes: number;
  /** Activations kept for the backward pass at this batch size. */
  activationBytes: number;
  /** Weights + gradients + optimizer state + activations. */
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
  let inShape = ir.input_shape;
  let activationValues = numel(ir.input_shape); // the input batch is kept too
  let widest = 0;
  for (const resolved of shapes.nodes) {
    const node = ir.nodes.find((n) => n.id === resolved.id);
    if (!node) break;
    // An unknown shape stops the walk: it comes from an opaque Custom node
    // (R4.6), whose own cost is unknowable, and continuing past it would
    // produce totals that read as the model's while omitting that block.
    // The server refuses outright; here the estimate stops and `complete`
    // on the shape result is what tells the UI to say so.
    if (resolved.output_shape === null) break;
    perNode.push({ id: node.id, type: node.type, flops: nodeFlops(node, inShape, resolved.output_shape) });
    activationValues += numel(resolved.output_shape);
    widest = Math.max(widest, numel(inShape) + numel(resolved.output_shape));
    inShape = resolved.output_shape;
  }

  const flopsPerSample = perNode.reduce((s, n) => s + n.flops, 0);
  const paramBytes = shapes.total_params * BYTES;
  const activationBytes = batch * activationValues * BYTES;
  return {
    perNode,
    flopsPerSample,
    trainFlopsPerSample: flopsPerSample * 3,
    paramBytes,
    activationBytes,
    trainingBytes: paramBytes * (1 + copies) + activationBytes,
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
