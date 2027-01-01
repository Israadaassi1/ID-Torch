import { describe, expect, it } from "vitest";

import fixtures from "./ir.fixtures.json";
import { inferShapes, irFromJson, type IrNode, type ModelIr } from "./ir";
import { estimateCost, formatBytes, formatFlops, nodeFlops } from "./ir-cost";

const node = (type: string, params: IrNode["params"] = {}): IrNode => ({ id: "n", type, params, inputs: [] });

// Every expected number below is worked out by hand in the comment beside it.
describe("nodeFlops", () => {
  it("Linear: 2·in·out plus the bias add", () => {
    // 2·20·64 + 64
    expect(nodeFlops(node("Linear", { in_features: 20, out_features: 64 }), [20], [64])).toBe(2624);
    expect(nodeFlops(node("Linear", { in_features: 20, out_features: 64, bias: false }), [20], [64])).toBe(2560);
  });

  it("Conv2d: 2·out·in·kh·kw·oh·ow plus the bias add", () => {
    const conv = node("Conv2d", { in_channels: 3, out_channels: 4, kernel_size: 3, padding: 1 });
    // 2·(4·3·3·3·8·8) + 4·8·8 = 13824 + 256
    expect(nodeFlops(conv, [3, 8, 8], [4, 8, 8])).toBe(14080);
    // rectangular kernel 3×5: 2·(4·3·3·5·8·8) + 256 = 23040 + 256
    const rect = node("Conv2d", { in_channels: 3, out_channels: 4, kernel_size: [3, 5], padding: [1, 2] });
    expect(nodeFlops(rect, [3, 8, 8], [4, 8, 8])).toBe(23296);
  });

  it("Conv1d: 2·out·in·k·ol plus the bias add", () => {
    // 2·(4·3·3·8) + 4·8 = 576 + 32
    const conv1d = node("Conv1d", { in_channels: 3, out_channels: 4, kernel_size: 3 });
    expect(nodeFlops(conv1d, [3, 10], [4, 8])).toBe(608);
  });

  it("ConvTranspose2d: same weight-usage count as a conv, keyed off the output size", () => {
    const deconv = node("ConvTranspose2d", {
      in_channels: 4, out_channels: 3, kernel_size: 3, stride: 2, padding: 1, output_padding: 1,
    });
    // 2·(4·3·3·3·16·16) + 3·16·16 = 55296 + 768
    expect(nodeFlops(deconv, [4, 8, 8], [3, 16, 16])).toBe(56064);
  });

  it("pooling: comparisons for max, additions for average, one pass for adaptive", () => {
    expect(nodeFlops(node("MaxPool2d", { kernel_size: 2 }), [4, 8, 8], [4, 4, 4])).toBe(192); // (4−1)·64
    expect(nodeFlops(node("AvgPool2d", { kernel_size: 2 }), [4, 8, 8], [4, 4, 4])).toBe(256); // 4·64
    expect(nodeFlops(node("AdaptiveAvgPool2d", { output_size: 1 }), [4, 8, 8], [4, 1, 1])).toBe(256); // every input once
    expect(nodeFlops(node("Upsample", { scale_factor: 2 }), [3, 4, 4], [3, 8, 8])).toBe(192); // one read per output
  });

  it("normalisation and activations scale with the output size", () => {
    expect(nodeFlops(node("BatchNorm2d", { num_features: 4 }), [4, 8, 8], [4, 8, 8])).toBe(512); // 2·256
    expect(nodeFlops(node("LayerNorm", { normalized_shape: 64 }), [10, 64], [10, 64])).toBe(1280); // 2·640
    expect(nodeFlops(node("GroupNorm", { num_groups: 2, num_channels: 4 }), [4, 8, 8], [4, 8, 8])).toBe(512); // 2·256
    expect(nodeFlops(node("ReLU"), [4, 8, 8], [4, 8, 8])).toBe(256);
    expect(nodeFlops(node("GELU"), [4, 8, 8], [4, 8, 8])).toBe(1024); // 4·256
    expect(nodeFlops(node("Softmax"), [10], [10])).toBe(50); // 5·10
  });

  it("LSTM/GRU: gates·2·hidden·(input+hidden) per step, per layer and direction", () => {
    // 5 steps · 4 gates · 2 · hidden 4 · (8 + 4)
    expect(nodeFlops(node("LSTM", { input_size: 8, hidden_size: 4 }), [5, 8], [4])).toBe(1920);
    // GRU: 5 · 3 · 2 · 4 · (6 + 4)
    expect(nodeFlops(node("GRU", { input_size: 6, hidden_size: 4 }), [5, 6], [4])).toBe(1200);
    // 2 layers, bidirectional, input 6: dirs·(layer1 5·4·2·4·10 + layer2 5·4·2·4·(8+4)) = 2·(1600 + 1920)
    const deep = node("LSTM", { input_size: 6, hidden_size: 4, num_layers: 2, bidirectional: true });
    expect(nodeFlops(deep, [5, 6], [8])).toBe(7040);
  });

  it("attention: 8·s·e² + 4·s²·e; transformer layer adds the feed-forward and norms", () => {
    expect(nodeFlops(node("MultiheadAttention", { embed_dim: 16, num_heads: 2 }), [10, 16], [10, 16])).toBe(26880);
    // 26880 + FFN 4·10·16·32 (=20480) + norms 4·10·16 (=640)
    const enc = node("TransformerEncoderLayer", { d_model: 16, nhead: 2, dim_feedforward: 32 });
    expect(nodeFlops(enc, [10, 16], [10, 16])).toBe(48000);
  });

  it("layers that do no arithmetic cost nothing", () => {
    for (const type of ["Flatten", "Dropout", "Embedding", "Identity"]) {
      expect(nodeFlops(node(type), [3, 4], [12])).toBe(0);
    }
  });

  it("does not throw on missing parameters", () => {
    expect(nodeFlops(node("Linear"), [4], [2])).toBe(0);
    expect(nodeFlops(node("LSTM"), [], [])).toBe(0);
  });
});

describe("estimateCost", () => {
  const mlp: ModelIr = {
    name: "M",
    input_shape: [20],
    output: "head",
    nodes: [
      { id: "fc1", type: "Linear", params: { in_features: 20, out_features: 4 }, inputs: [] },
      { id: "act", type: "ReLU", params: {}, inputs: ["fc1"] },
      { id: "head", type: "Linear", params: { in_features: 4, out_features: 2 }, inputs: ["act"] },
    ],
  };
  const shapes = inferShapes(mlp);

  it("sums per-layer FLOPs and models training as forward + 2× backward", () => {
    const c = estimateCost(mlp, shapes);
    // fc1: 2·20·4 + 4 = 164 · relu: 4 · head: 2·4·2 + 2 = 18
    expect(c.perNode.map((n) => n.flops)).toEqual([164, 4, 18]);
    expect(c.flopsPerSample).toBe(186);
    expect(c.trainFlopsPerSample).toBe(558);
  });

  it("estimates Adam training memory: weights + grads + 2 moments, plus saved activations", () => {
    const c = estimateCost(mlp, shapes, { batch: 10, optimizer: "adam" });
    // params = (20·4+4) + (4·2+2) = 94 → 376 B of weights
    expect(c.paramBytes).toBe(376);
    // activations = batch 10 · (input 20 + 4 + 4 + 2) · 4 B = 1200 B
    expect(c.activationBytes).toBe(1200);
    // weights + grads + 2 moments = 4 × 376 = 1504, + 1200
    expect(c.trainingBytes).toBe(2704);
  });

  it("uses fewer optimizer copies for SGD", () => {
    // weights + grads + momentum = 3 × 376 = 1128, + 1200
    expect(estimateCost(mlp, shapes, { batch: 10, optimizer: "sgd" }).trainingBytes).toBe(2328);
  });

  it("inference needs weights plus only the widest layer's input and output", () => {
    // widest = fc1: 20 + 4 = 24 → 10 · 24 · 4 = 960, + 376
    expect(estimateCost(mlp, shapes, { batch: 10 }).inferenceBytes).toBe(1336);
  });

  it("scales activation memory with batch size but not weight memory", () => {
    const small = estimateCost(mlp, shapes, { batch: 8 });
    const big = estimateCost(mlp, shapes, { batch: 64 });
    expect(big.paramBytes).toBe(small.paramBytes);
    expect(big.activationBytes).toBe(8 * small.activationBytes);
  });

  it("clamps a nonsense batch size to 1", () => {
    for (const batch of [0, -5, 0.4]) expect(estimateCost(mlp, shapes, { batch }).batch).toBe(1);
  });

  it("still reports the layers that resolve when a later shape is wrong", () => {
    const broken: ModelIr = {
      ...mlp,
      nodes: [mlp.nodes[0], { ...mlp.nodes[1] }, { ...mlp.nodes[2], params: { in_features: 99, out_features: 2 } }],
    };
    const s = inferShapes(broken);
    expect(s.error?.nodeId).toBe("head");
    expect(estimateCost(broken, s).perNode.map((n) => n.id)).toEqual(["fc1", "act"]);
  });

  it("gives sensible totals for the reference CNN from the shared fixtures", () => {
    const ir = irFromJson(fixtures.valid.cnn.ir)!;
    const c = estimateCost(ir, inferShapes(ir), { batch: 32 });
    expect(c.perNode).toHaveLength(ir.nodes.length);
    // conv1 alone: 2·(32·3·9·32·32)… the first conv dominates a small CNN's cost.
    expect(c.flopsPerSample).toBeGreaterThan(1_000_000);
    expect(c.perNode.every((n) => Number.isFinite(n.flops) && n.flops >= 0)).toBe(true);
    expect(c.trainingBytes).toBeGreaterThan(c.inferenceBytes);
    expect(c.paramBytes).toBe(fixtures.valid.cnn.report.total_params * 4);
  });
});

describe("formatting", () => {
  it("formats FLOPs in decimal steps", () => {
    expect(formatFlops(0)).toBe("0 FLOPs");
    expect(formatFlops(999)).toBe("999 FLOPs");
    expect(formatFlops(1_234)).toBe("1.23 KFLOPs");
    expect(formatFlops(45_600_000)).toBe("45.6 MFLOPs");
    expect(formatFlops(2.5e9)).toBe("2.5 GFLOPs");
  });
  it("formats bytes in binary steps", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(1536)).toBe("1.5 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5 MB");
    expect(formatBytes(3.2 * 1024 ** 3)).toBe("3.2 GB");
  });
});

describe("estimateCost with branches", () => {
  it("costs each layer from what it reads, not from the line above", () => {
    const ir = irFromJson(fixtures.valid.concat_channels.ir)!;
    const cost = estimateCost(ir, inferShapes(ir));
    // Both convs read the 3-channel input; `b` would cost far more if it were fed `a`.
    expect(cost.perNode.map((n) => n.flops)).toEqual([
      2 * 4 * 3 * 9 * 64 + 4 * 64,
      2 * 6 * 3 * 9 * 64 + 6 * 64,
      0,
      2 * 2 * 10 * 9 * 64 + 2 * 64,
    ]);
  });

  it.each(["backbone_frozen", "backbone_trainable"] as const)("matches the server for %s", (name) => {
    const { ir: raw, flops, training } = fixtures.valid[name];
    const ir = irFromJson(raw)!;
    const cost = estimateCost(ir, inferShapes(ir));
    expect(Object.fromEntries(cost.perNode.map((n) => [n.id, n.flops]))).toEqual(flops);
    expect({
      train_flops_per_sample: cost.trainFlopsPerSample,
      activation_bytes: cost.activationBytes,
      training_bytes: cost.trainingBytes,
    }).toEqual(training);
  });

  it("still costs the branches declared after a layer of unknown shape", () => {
    const ir = irFromJson(fixtures.valid.concat_channels.ir)!;
    const walk = inferShapes(ir);
    const nodes = walk.nodes.map((n) => (n.id === "a" ? { ...n, output_shape: null } : n));
    expect(estimateCost(ir, { ...walk, nodes }).perNode.map((n) => n.id)).toContain("b");
  });

  it("counts an Add as one sum per extra branch", () => {
    const ir = irFromJson(fixtures.valid.residual_add.ir)!;
    const add = estimateCost(ir, inferShapes(ir)).perNode.find((n) => n.id === "add")!;
    expect(add.flops).toBe(8 * 8 * 8);
  });
});

describe("parity with studio_ir.cost", () => {
  for (const name of ["encoder_decoder", "slice_last_dim"] as const) {
    it(`matches build_cost_report for ${name}`, () => {
      const { ir, flops } = fixtures.valid[name];
      const model = irFromJson(ir)!;
      const perNode = estimateCost(model, inferShapes(model)).perNode;
      expect(Object.fromEntries(perNode.map((n) => [n.id, n.flops]))).toEqual(flops);
    });
  }
});
