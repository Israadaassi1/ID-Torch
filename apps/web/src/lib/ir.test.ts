import { describe, expect, it } from "vitest";

// Ground truth produced by packages/ir (studio_ir.shapes.build_shape_report),
// so these tests fail if the TS port drifts from the server's rules.
import fixtures from "./ir.fixtures.json";
import {
  CUSTOM_LAYER_TYPE,
  LAYERS,
  customClassName,
  defaultParams,
  formatParam,
  inferShapes,
  insertLayer,
  irFromJson,
  moveLayer,
  nextNodeId,
  parseSize,
  relink,
  removeLayer,
  renameLayer,
  setParam,
  structureProblems,
  type ModelIr,
} from "./ir";

const asIr = (raw: unknown) => irFromJson(raw)!;

describe("inferShapes parity with the server", () => {
  for (const [name, { ir, report }] of Object.entries(fixtures.valid)) {
    it(`matches build_shape_report for ${name}`, () => {
      const result = inferShapes(asIr(ir));
      expect(result.error).toBeNull();
      expect(result.total_params).toBe(report.total_params);
      expect(result.output_shape).toEqual(report.output_shape);
      expect(
        result.nodes.map((n) => ({
          id: n.id,
          type: n.type,
          output_shape: n.output_shape,
          param_count: n.param_count,
        })),
      ).toEqual(report.nodes);
    });
  }

  for (const [name, { ir, message }] of Object.entries(fixtures.errors)) {
    it(`reports the server's message for ${name}`, () => {
      const result = inferShapes(asIr(ir));
      expect(result.error?.message).toBe(message);
    });
  }

  it("stops at the first failing node and keeps the shapes before it", () => {
    const { ir } = fixtures.errors.second_layer_fails;
    const result = inferShapes(asIr(ir));
    expect(result.error?.nodeId).toBe("fc2");
    expect(result.nodes.map((n) => n.id)).toEqual(["fc1"]);
    expect(result.output_shape).toEqual([8]);
  });
});

const mlp = (): ModelIr => asIr(fixtures.valid.mlp.ir);

describe("graph edits", () => {
  it("relink rewires a sequential chain and the output", () => {
    const ir = relink({ ...mlp(), nodes: mlp().nodes.slice(1) });
    expect(ir.nodes[0].inputs).toEqual([]);
    expect(ir.nodes[1].inputs).toEqual([ir.nodes[0].id]);
    expect(ir.output).toBe("head");
  });

  it("insertLayer seeds params from the shape flowing into that position", () => {
    const { ir, id } = insertLayer(mlp(), "Linear", "fc1");
    expect(id).toBe("linear_1");
    const added = ir.nodes.find((n) => n.id === id)!;
    expect(added.params).toEqual({ in_features: 64, out_features: 64 });
    expect(ir.nodes.map((n) => n.id)).toEqual(["fc1", "linear_1", "ln", "act", "head"]);
    expect(ir.nodes[1].inputs).toEqual(["fc1"]);
    expect(ir.nodes[2].inputs).toEqual(["linear_1"]);
  });

  it("insertLayer appends when no anchor is given", () => {
    const { ir } = insertLayer(mlp(), "Softmax", null);
    expect(ir.nodes[ir.nodes.length - 1].type).toBe("Softmax");
    expect(ir.output).toBe(ir.nodes[ir.nodes.length - 1].id);
  });

  it("removeLayer relinks around the gap", () => {
    const ir = removeLayer(mlp(), "ln");
    expect(ir.nodes.map((n) => n.id)).toEqual(["fc1", "act", "head"]);
    expect(ir.nodes[1].inputs).toEqual(["fc1"]);
  });

  it("moveLayer swaps neighbours and ignores out-of-range moves", () => {
    const moved = moveLayer(mlp(), "act", -1);
    expect(moved.nodes.map((n) => n.id)).toEqual(["fc1", "act", "ln", "head"]);
    expect(moveLayer(mlp(), "fc1", -1)).toEqual(mlp());
    expect(moveLayer(mlp(), "head", 1)).toEqual(mlp());
  });

  it("setParam sets and clears a param without mutating the original", () => {
    const original = mlp();
    const changed = setParam(original, "fc1", "out_features", 128);
    expect(changed.nodes[0].params.out_features).toBe(128);
    expect(original.nodes[0].params.out_features).toBe(64);
    const cleared = setParam(changed, "fc1", "out_features", undefined);
    expect("out_features" in cleared.nodes[0].params).toBe(false);
  });

  it("renameLayer keeps the chain linked", () => {
    const ir = renameLayer(mlp(), "fc1", "encoder");
    expect(ir.nodes[0].id).toBe("encoder");
    expect(ir.nodes[1].inputs).toEqual(["encoder"]);
  });

  it("a layer inserted with a wrong-shape neighbour is reported, not thrown", () => {
    const { ir } = insertLayer(mlp(), "Conv2d", "fc1");
    expect(inferShapes(ir).error?.nodeId).toBe("conv2d_1");
  });
});

describe("nextNodeId", () => {
  it("snake-cases the type and avoids collisions", () => {
    expect(nextNodeId("Conv2d", [])).toBe("conv2d_1");
    expect(nextNodeId("Conv2d", ["conv2d_1", "conv2d_2"])).toBe("conv2d_3");
    expect(nextNodeId("MultiheadAttention", [])).toBe("multihead_attention_1");
    expect(nextNodeId("BatchNorm2d", [])).toBe("batch_norm2d_1");
  });
});

describe("defaultParams", () => {
  it("wires channel/feature counts to the incoming shape", () => {
    expect(defaultParams("Conv2d", [8, 16, 16]).in_channels).toBe(8);
    expect(defaultParams("BatchNorm2d", [8, 16, 16]).num_features).toBe(8);
    expect(defaultParams("Linear", [50]).in_features).toBe(50);
    expect(defaultParams("LayerNorm", [10, 64]).normalized_shape).toBe(64);
    expect(defaultParams("LSTM", [10, 64]).input_size).toBe(64);
  });
  it("gives parameter-free layers empty params", () => {
    expect(defaultParams("ReLU", [3])).toEqual({});
    expect(defaultParams("Flatten", [3, 4, 4])).toEqual({});
  });
});

describe("structureProblems", () => {
  it("accepts a valid graph", () => {
    expect(structureProblems(mlp())).toEqual([]);
  });
  it("flags bad names, ids, shapes and missing required params", () => {
    const ir = mlp();
    ir.name = "1bad";
    ir.input_shape = [0];
    ir.nodes[0].id = "Bad-Id";
    delete ir.nodes[3].params.out_features;
    const problems = structureProblems(ir).join("\n");
    expect(problems).toMatch(/Model name/);
    expect(problems).toMatch(/Input shape/);
    expect(problems).toMatch(/"Bad-Id"/);
    expect(problems).toMatch(/head: out_features is required/);
  });
  it("flags duplicate ids, Python keywords and an empty graph", () => {
    const ir = mlp();
    ir.nodes[1].id = "fc1";
    ir.nodes[2].id = "class";
    const problems = structureProblems(ir).join("\n");
    expect(problems).toMatch(/Duplicate layer id "fc1"/);
    expect(problems).toMatch(/"class"/);
    expect(structureProblems({ ...mlp(), nodes: [] })).toContain("Add at least one layer.");
  });
});

describe("param text", () => {
  it("parseSize handles ints and pairs", () => {
    expect(parseSize("3")).toBe(3);
    expect(parseSize("3, 5")).toEqual([3, 5]);
    expect(parseSize("3 5")).toEqual([3, 5]);
  });
  it("parseSize rejects junk", () => {
    expect(parseSize("")).toBeNull();
    expect(parseSize("a")).toBeNull();
    expect(parseSize("1,2,3")).toBeNull();
    expect(parseSize("-1")).toBeNull();
    expect(parseSize("1.5")).toBeNull();
  });
  it("formatParam round-trips", () => {
    expect(formatParam([3, 5])).toBe("3, 5");
    expect(formatParam(0.3)).toBe("0.3");
    expect(formatParam(undefined)).toBe("");
  });
});

describe("irFromJson", () => {
  it("rejects non-IR values", () => {
    expect(irFromJson(null)).toBeNull();
    expect(irFromJson({ name: "x" })).toBeNull();
  });
});

// ── The opaque custom-module node (R4.6, FR-5.4) ──────────────────────────
//
// Mirrors packages/ir/tests/test_custom_node.py: a layer the IR cannot
// express is unknown, not invalid, and the distinction is the whole point —
// reporting it as a shape error would tell the user their model is broken
// when it runs perfectly well.

const CUSTOM_IR: ModelIr = {
  name: "Partly",
  input_shape: [8],
  nodes: [
    { id: "fc1", type: "Linear", params: { in_features: 8, out_features: 4 }, inputs: [] },
    { id: "block", type: CUSTOM_LAYER_TYPE, params: { class_name: "MyBlock" }, inputs: ["fc1"] },
    { id: "act", type: "ReLU", params: {}, inputs: ["block"] },
  ],
  output: "act",
};

describe("custom-module node shape inference", () => {
  it("reports an opaque node as unknown rather than as a shape error", () => {
    const result = inferShapes(CUSTOM_IR);
    expect(result.error).toBeNull();
    expect(result.nodes[1].output_shape).toBeNull();
    expect(result.nodes[1].param_count).toBeNull();
  });

  it("propagates unknown to every later node", () => {
    // Inference cannot resume: the next node's input is genuinely
    // unknowable, so a shape there would be invented, not inferred.
    const result = inferShapes(CUSTOM_IR);
    expect(result.nodes.map((n) => n.output_shape)).toEqual([[4], null, null]);
    expect(result.output_shape).toBeNull();
  });

  it("marks the walk incomplete and counts only known parameters", () => {
    const result = inferShapes(CUSTOM_IR);
    expect(result.complete).toBe(false);
    expect(result.total_params).toBe(8 * 4 + 4);
  });

  it("leaves a fully supported model complete and unchanged", () => {
    const result = inferShapes({
      name: "Plain",
      input_shape: [4],
      nodes: [
        { id: "fc", type: "Linear", params: { in_features: 4, out_features: 2 }, inputs: [] },
      ],
      output: "fc",
    });
    expect(result.complete).toBe(true);
    expect(result.output_shape).toEqual([2]);
    expect(result.total_params).toBe(4 * 2 + 2);
  });
});

describe("customClassName", () => {
  it("reads the module name the parser recorded", () => {
    expect(customClassName(CUSTOM_IR.nodes[1])).toBe("MyBlock");
  });

  it("falls back to a readable label when the name is missing", () => {
    // The diagram must still render something rather than "undefined".
    expect(customClassName({ id: "b", type: "Custom", params: {}, inputs: [] })).toBe(
      "custom module",
    );
  });
});

describe("structureProblems with a custom module", () => {
  it("explains why the builder cannot save such a model", () => {
    // Surfaced before the save rather than after: the server refuses to
    // generate code whose body it does not have, so letting the user
    // arrange layers and then collect a 422 would waste their work.
    const problems = structureProblems(CUSTOM_IR);
    expect(problems.some((p) => p.includes("custom module"))).toBe(true);
    expect(problems.some((p) => p.includes("source"))).toBe(true);
  });

  it("does not flag a fully supported model", () => {
    const problems = structureProblems({
      name: "Plain",
      input_shape: [4],
      nodes: [
        { id: "fc", type: "Linear", params: { in_features: 4, out_features: 2 }, inputs: [] },
      ],
      output: "fc",
    });
    expect(problems).toEqual([]);
  });
});

describe("the layer catalog", () => {
  it("does not offer the opaque node as something to insert", () => {
    // The builder can draw one that came from parsing a model's source,
    // but has no business offering to add one: it cannot supply a body.
    expect(LAYERS.some((l) => l.type === CUSTOM_LAYER_TYPE)).toBe(false);
  });
});
