import { describe, expect, it } from "vitest";

import fixtures from "./ir.fixtures.json";
import { INPUT, OPEN, irFromJson, setParam, walkShapes, type ModelIr } from "./ir";
import {
  addAfter,
  addLoose,
  connect,
  disconnect,
  edges,
  fillOpened,
  freeSpot,
  renamedIn,
  fromIr,
  hitTest,
  insertOnEdge,
  isChain,
  layout,
  moveNode,
  NODE_H,
  NODE_W,
  outPort,
  record,
  redo,
  removeNode,
  renameNode,
  saveProblems,
  sinks,
  startHistory,
  toIr,
  undo,
  bezier,
  curve,
  type Edit,
  type Graph,
} from "./ir-graph";

const load = (name: keyof typeof fixtures.valid): Graph =>
  fromIr(irFromJson(fixtures.valid[name].ir)!);
const mlp = () => load("mlp");
const residual = () => load("residual_add");
const setSize = (g: Graph, id: string, name: string, value: number | undefined): Graph => ({
  ...g,
  nodes: setParam({ ...g, output: "" }, id, name, value).nodes,
});
const inputsOf = (g: Graph, id: string) => g.nodes.find((n) => n.id === id)!.inputs;
const ids = (g: Graph) => g.nodes.map((n) => n.id);
const done = (edit: Edit): Graph => {
  expect(edit.error).toBeNull();
  return edit.graph!;
};

describe("IR round trip", () => {
  for (const [name, { ir }] of Object.entries(fixtures.valid)) {
    it(`leaves ${name} unchanged`, () => {
      expect(toIr(fromIr(irFromJson(ir)!))).toEqual(irFromJson(ir) as ModelIr);
    });
  }

  it("keeps a Custom node and its class name, and blocks saving it", () => {
    const g = load("custom_on_a_branch");
    expect(g.nodes[1].params).toEqual({ class_name: "MyBlock" });
    expect(saveProblems(g).join()).toMatch(/custom module/);
  });
});

describe("connect", () => {
  const refused = (edit: Edit) => {
    expect(edit.graph).toBeNull();
    return edit.error!;
  };

  it("refuses a loop", () => {
    const g = disconnect(residual(), INPUT, "stem");
    expect(refused(connect(g, "act", "stem"))).toMatch(/loop: act already depends on stem/);
    expect(refused(connect(g, "stem", "stem"))).toMatch(/itself/);
  });

  it("refuses a second input on a single-input layer", () => {
    expect(refused(connect(mlp(), "fc1", "head"))).toMatch(/head takes one input/);
  });

  it("refuses a wrong shape for the target with the server's words", () => {
    const g = disconnect(mlp(), "act", "head");
    expect(refused(connect(g, INPUT, "head"))).toBe(
      "head: Linear in_features=64 but the incoming feature size is 20.",
    );
  });

  it("refuses a merge shape mismatch", () => {
    const { graph, id } = addLoose(residual(), "Add");
    const one = done(connect(graph, "stem", id));
    const two = addLoose(one, "MaxPool2d");
    const pooled = done(connect({ ...two.graph, nodes: two.graph.nodes.map((n) =>
      n.id === two.id ? { ...n, params: { kernel_size: 2 } } : n) }, "stem", two.id));
    expect(refused(connect(pooled, two.id, id))).toMatch(/Add needs identical shapes/);
  });

  it("refuses the model input on a merge, and the same source twice", () => {
    const { graph, id } = addLoose(mlp(), "Add");
    expect(refused(connect(graph, INPUT, id))).toMatch(/Identity/);
    expect(refused(connect(done(connect(graph, "fc1", id)), "fc1", id))).toMatch(/already reads from fc1/);
  });

  it("replaces one input of a merge, keeping the order", () => {
    const g = done(connect(residual(), "conv", "add", 0));
    expect(inputsOf(g, "add")).toEqual(["conv", "stem"]);
  });

  it("fills an unconnected layer's input size from what first feeds it", () => {
    const { graph, id } = addLoose(mlp(), "Linear");
    expect(graph.nodes.find((n) => n.id === id)!.params).toEqual({ out_features: 64 });
    const g = done(connect(graph, "head", id));
    expect(g.nodes.find((n) => n.id === id)!.params).toEqual({ in_features: 2, out_features: 64 });
  });

  it("keeps declarations before use when an earlier layer is rewired to a later one", () => {
    const { graph, id } = addLoose(mlp(), "Identity");
    const g = done(connect(disconnect(graph, "fc1", "ln"), id, "ln"));
    expect(ids(g).indexOf(id)).toBeLessThan(ids(g).indexOf("ln"));
  });
});

describe("what a connection is refused for", () => {
  // `ln` waits for an input; `id_1` will feed it from the 20-wide model input.
  const waiting = () => {
    const { graph, id } = addLoose(disconnect(mlp(), "fc1", "ln"), "Identity");
    return { graph: done(connect(graph, id, "ln")), id };
  };

  it("is not an error further down than the target: that is shown there", () => {
    const { graph, id } = waiting();
    const g = done(connect(graph, INPUT, id));
    expect([...walkShapes(g.input_shape, g.nodes).errors.keys()]).toEqual(["ln"]);
  });

  it("is an error at the target even when another layer already says the same words", () => {
    const pool = (id: string, inputs: string[]) => ({ id, type: "MaxPool2d", params: { kernel_size: 4 }, inputs });
    const g: Graph = { name: "M", input_shape: [1, 2, 2], nodes: [pool("a", [INPUT]), pool("b", [])] };
    expect(connect(g, INPUT, "b").error).toMatch(/collapses/);
  });

  it("is an error at the reader of a spliced layer", () => {
    const edit = insertOnEdge(load("cnn"), "Flatten", { from: "pool1", to: "conv2", slot: 0 });
    expect(edit.error).toMatch(/conv2/);
  });

  it("splices a layer that only upsets a later one", () => {
    const layer = (id: string, type: string, input: string, params = {}) => ({ id, type, params, inputs: [input] });
    const g: Graph = {
      name: "M",
      input_shape: [3, 8, 8],
      nodes: [layer("a", "ReLU", INPUT), layer("ln", "LayerNorm", "a", { normalized_shape: 8 })],
    };
    const spliced = done(insertOnEdge(g, "MaxPool2d", { from: INPUT, to: "a", slot: 0 }));
    expect([...walkShapes(spliced.input_shape, spliced.nodes).errors.keys()]).toEqual(["ln"]);
  });

  it("lets Flatten go where a Linear is asking for it", () => {
    const conv: Graph = {
      name: "M",
      input_shape: [3, 8, 8],
      nodes: [{ id: "conv", type: "Conv2d", params: { in_channels: 3, out_channels: 4, kernel_size: 3 }, inputs: [INPUT] }],
    };
    const { graph, id } = addAfter(conv, "Linear", "conv");
    expect(walkShapes(graph.input_shape, graph.nodes).errors.get(id)).toMatch(/Add a Flatten layer first/);
    done(insertOnEdge(graph, "Flatten", { from: "conv", to: id, slot: 0 }));
  });

  it("refuses to splice into a connection that does not exist", () => {
    expect(insertOnEdge(mlp(), "ReLU", { from: "gone", to: "ln", slot: 0 }).error).toBe(
      "That connection no longer exists.",
    );
  });
});

describe("saveProblems", () => {
  it("accepts chains and branches", () => {
    expect(saveProblems(mlp())).toEqual([]);
    expect(saveProblems(residual())).toEqual([]);
  });

  it("names a loose layer, a one-branch merge and a second output", () => {
    expect(saveProblems(addLoose(mlp(), "ReLU").graph).join("\n")).toMatch(/re_lu_1 has no input[\s\S]*head, re_lu_1/);
    const g = disconnect(residual(), "stem", "add");
    expect(saveProblems(g)).toContain("add: Add needs at least 2 inputs.");
  });
});

describe("addAfter", () => {
  it("seeds params from the shape at that position and takes over the readers", () => {
    const { graph, id } = addAfter(mlp(), "Linear", "fc1");
    expect(id).toBe("linear_1");
    expect(graph.nodes.find((n) => n.id === id)!.params).toEqual({ in_features: 64, out_features: 64 });
    expect(ids(graph)).toEqual(["fc1", "linear_1", "ln", "act", "head"]);
    expect(inputsOf(graph, "ln")).toEqual(["linear_1"]);
  });

  it("appends after the output when nothing is selected", () => {
    const { graph, id } = addAfter(mlp(), "Softmax", null);
    expect(toIr(graph).output).toBe(id);
    expect(inputsOf(graph, id)).toEqual(["head"]);
  });

  it("rewires every branch that read the anchor", () => {
    const { graph, id } = addAfter(residual(), "ReLU", "stem");
    expect(inputsOf(graph, "conv")).toEqual([id]);
    expect(inputsOf(graph, "add")).toEqual(["bn", id]);
  });
});

describe("graphs with many branches", () => {
  it("checks a connection without walking every path", () => {
    let g = fromIr(irFromJson(fixtures.valid.mlp.ir)!);
    for (let i = 0; i < 40; i++) {
      const skip = g.nodes.at(-1)!.id;
      const branch = addAfter(g, "Identity", skip);
      const merged = addAfter(branch.graph, "Add", branch.id);
      g = done(connect(merged.graph, skip, merged.id));
    }
    const loose = addLoose(g, "Identity");
    const started = Date.now();
    done(connect(loose.graph, g.nodes.at(-1)!.id, loose.id));
    expect(Date.now() - started).toBeLessThan(2000);
  }, 10_000);
});

describe("adding after a layer whose shape is not known yet", () => {
  it("leaves the input size open, and fills it when the branch is complete", () => {
    const add = addAfter(residual(), "Add", "act");
    const conv = addAfter(add.graph, "Conv2d", add.id);
    expect(conv.graph.nodes.find((n) => n.id === conv.id)!.params).not.toHaveProperty("in_channels");
    const g = done(connect(conv.graph, "stem", add.id));
    expect(g.nodes.find((n) => n.id === conv.id)!.params.in_channels).toBe(8);
  });
});

describe("sizes left open", () => {
  it("are filled when any edit makes the incoming shape known", () => {
    const broken = setSize(mlp(), "fc1", "in_features", 7);
    const added = addAfter(broken, "Linear", "fc1");
    expect(added.graph.nodes.find((n) => n.id === added.id)!.params).not.toHaveProperty("in_features");
    const fixed = fillOpened(added.graph, setSize(added.graph, "fc1", "in_features", 20));
    expect(fixed.nodes.find((n) => n.id === added.id)!.params.in_features).toBe(64);
  });

  it("but a size the user clears stays cleared", () => {
    const cleared = setSize(mlp(), "head", "in_features", undefined);
    expect(fillOpened(mlp(), cleared)).toBe(cleared);
  });
});

describe("view helpers", () => {
  it("recognises a rename, and nothing else, between two graphs", () => {
    const g = residual();
    expect(renamedIn(g, done(renameNode(g, "stem", "first")))).toEqual(["stem", "first"]);
    expect(renamedIn(g, removeNode(g, "bn"))).toBeNull();
    expect(renamedIn(g, addAfter(g, "ReLU", "stem").graph)).toBeNull();
  });

  it("moves a dropped layer clear of the ones already there", () => {
    const at = layout(residual());
    const spot = freeSpot(at, { ...at.get("conv")! });
    for (const p of at.values()) {
      expect(Math.abs(p.x - spot.x) >= NODE_W || Math.abs(p.y - spot.y) >= NODE_H).toBe(true);
    }
  });
});

describe("insertOnEdge", () => {
  it("splices in a layer that keeps the shape", () => {
    const edit = insertOnEdge(mlp(), "Linear", { from: "fc1", to: "ln", slot: 0 });
    const g = done(edit);
    expect(g.nodes.find((n) => n.id === edit.id)!.params).toEqual({ in_features: 64, out_features: 64 });
    expect(inputsOf(g, "ln")).toEqual([edit.id]);
    expect(saveProblems(g)).toEqual([]);
  });

  it("refuses a layer that cannot read what flows there", () => {
    expect(insertOnEdge(mlp(), "Conv2d", { from: "fc1", to: "ln", slot: 0 }).error).toMatch(
      /Conv2d expects \(C, H, W\)/,
    );
  });

  it("refuses one that would break what comes after", () => {
    const edit = insertOnEdge(load("cnn"), "Flatten", { from: "conv1", to: "bn1", slot: 0 });
    expect(edit.error).toMatch(/bn1: BatchNorm2d/);
  });
});

describe("removeNode", () => {
  it("passes the input on", () => {
    const g = removeNode(mlp(), "ln");
    expect(inputsOf(g, "act")).toEqual(["fc1"]);
    expect(saveProblems(g)).toEqual([]);
  });

  it("does not duplicate a merge branch or give a merge the raw input", () => {
    expect(inputsOf(removeNode(removeNode(residual(), "bn"), "conv"), "add")).toEqual(["stem"]);
    expect(inputsOf(removeNode(residual(), "stem"), "add")).toEqual(["bn"]);
  });

  it("continues from the first branch when a merge is deleted", () => {
    const g = removeNode(residual(), "add");
    expect(inputsOf(g, "act")).toEqual(["bn"]);
    expect(sinks(g).map((n) => n.id)).toEqual(["act"]);
  });
});

describe("renameNode and moveNode", () => {
  it("rename follows every reference", () => {
    const g = done(renameNode(residual(), "stem", "first"));
    expect(inputsOf(g, "add")).toEqual(["bn", "first"]);
    expect(inputsOf(g, "conv")).toEqual(["first"]);
  });

  it("rename refuses a taken or empty id, which would merge connections", () => {
    expect(renameNode(residual(), "stem", "conv").error).toMatch(/already called "conv"/);
    expect(renameNode(residual(), "stem", "").error).toBeTruthy();
  });

  it("move reorders a chain and leaves a branched graph alone", () => {
    const g = moveNode(mlp(), "act", -1);
    expect(ids(g)).toEqual(["fc1", "act", "ln", "head"]);
    expect(inputsOf(g, "ln")).toEqual(["act"]);
    expect(moveNode(mlp(), "fc1", -1).nodes).toEqual(mlp().nodes);
    const branched = residual();
    expect(isChain(branched)).toBe(false);
    expect(moveNode(branched, "conv", 1)).toBe(branched);
  });
});

describe("walkShapes", () => {
  it("leaves an unconnected layer and its readers unknown, and other branches inferred", () => {
    const g = disconnect(load("concat_channels"), INPUT, "b");
    const walk = walkShapes(g.input_shape, g.nodes);
    expect(walk.errors.size).toBe(0);
    expect(walk.nodes.map((n) => n.output_shape)).toEqual([[4, 8, 8], null, null, null]);
  });
});

describe("history", () => {
  it("undoes and redoes, merging edits that share a key", () => {
    const [a, b, c] = [mlp(), residual(), load("cnn")];
    let h = record(record(startHistory(a), b, "name"), c, "name");
    expect(undo(h).present).toBe(a);
    expect(redo(undo(h)).present).toBe(c);
    h = record(undo(h), b);
    expect(h.future).toEqual([]);
    expect(undo(startHistory(a)).present).toBe(a);
  });
});

describe("layout and hit testing", () => {
  const g = residual();
  const at = layout(g);

  it("puts every layer below everything it reads, without overlap", () => {
    for (const e of edges(g)) expect(at.get(e.to)!.y).toBeGreaterThan(at.get(e.from)!.y);
    const two = layout(load("concat_channels"));
    expect(Math.abs(two.get("a")!.x - two.get("b")!.x)).toBeGreaterThanOrEqual(NODE_W);
  });

  it("finds ports, nodes, edges and nothing", () => {
    const node = at.get("conv")!;
    expect(hitTest(g, at, outPort(node))).toEqual({ kind: "out", id: "conv" });
    expect(hitTest(g, at, { x: node.x + 5, y: node.y + NODE_H / 2 })).toEqual({ kind: "node", id: "conv" });
    expect(hitTest(g, at, { x: 5000, y: 5000 })).toBeNull();
  });

  it("bows a skip connection clear of the layers it skips, so it can be hit", () => {
    const skip = edges(g).find((e) => e.from === "stem" && e.to === "add")!;
    const middle = bezier(curve(g, at, skip), 0.5);
    expect(hitTest(g, at, middle)).toEqual({ kind: "edge", edge: skip });
  });
});

describe("the two-role decoder layer", () => {
  const seq2seq = () => load("encoder_decoder");
  const open = () => disconnect(disconnect(seq2seq(), "tgt_emb", "dec"), "enc", "dec");

  it("keeps Memory in place when Target is disconnected, and will not save", () => {
    const g = disconnect(seq2seq(), "tgt_emb", "dec");
    expect(inputsOf(g, "dec")).toEqual([OPEN, "enc"]);
    expect(edges(g).filter((e) => e.to === "dec")).toEqual([{ from: "enc", to: "dec", slot: 1 }]);
    expect(saveProblems(g)).toContain("dec: connect the target input.");
    expect(toIr(g).nodes.find((n) => n.id === "dec")!.inputs).toEqual(["enc"]);
    expect([...layout(g).keys()]).toContain("dec");
  });

  it("fills the first free role on a drag, then refuses a third naming both", () => {
    const g = done(connect(open(), "enc", "dec"));
    expect(inputsOf(g, "dec")).toEqual(["enc", OPEN]);
    const both = done(connect(g, "tgt_emb", "dec"));
    expect(inputsOf(both, "dec")).toEqual(["enc", "tgt_emb"]);
    expect(connect(both, "src_emb", "dec").error).toBe(
      "dec already has a target and a memory input. Delete one of those connections first.",
    );
  });

  it("swaps the roles, with both filled or only one", () => {
    const swapped = done(connect(seq2seq(), "enc", "dec", 0));
    expect(inputsOf(swapped, "dec")).toEqual(["enc", "tgt_emb"]);
    const one = done(connect(open(), "enc", "dec"));
    expect(inputsOf(done(connect(one, "enc", "dec", 1)), "dec")).toEqual([OPEN, "enc"]);
  });

  it("names the role in a refusal", () => {
    expect(connect(open(), "src", "dec").error).toBe(
      "Target input of dec: dec: TransformerDecoderLayer target expects (seq_len, d_model), got [5].",
    );
    expect(connect(open(), INPUT, "dec", 1).error).toMatch(/^Memory input of dec: .*model input/);
    expect(connect(open(), "head", "dec").error).toMatch(/^Target input of dec: That would make a loop/);
  });

  it("starts both roles open when added loose, and takes d_model from the first connection", () => {
    const { graph, id } = addLoose(seq2seq(), "TransformerDecoderLayer");
    expect(inputsOf(graph, id)).toEqual([OPEN, OPEN]);
    const next = done(connect(graph, "enc", id, 1));
    expect(next.nodes.find((n) => n.id === id)!.params.d_model).toBe(8);
  });

  it("takes the target when added after a layer or inserted into a connection", () => {
    const added = addAfter(seq2seq(), "TransformerDecoderLayer", "dec");
    expect(inputsOf(added.graph, added.id)).toEqual(["dec", OPEN]);
    expect(inputsOf(added.graph, "head")).toEqual([added.id]);
    const inserted = insertOnEdge(seq2seq(), "TransformerDecoderLayer", { from: "dec", to: "head", slot: 0 });
    expect(inputsOf(done(inserted), inserted.id)).toEqual(["dec", OPEN]);
  });

  it("opens the role of a deleted layer that cannot be healed, and heals the other", () => {
    // tgt_emb reads tgt, which then takes its place as target.
    expect(inputsOf(removeNode(seq2seq(), "tgt_emb"), "dec")).toEqual(["tgt", "enc"]);
    const g = removeNode(removeNode(removeNode(seq2seq(), "enc"), "src_emb"), "src");
    expect(inputsOf(g, "dec")).toEqual(["tgt_emb", OPEN]);
    // Deleting the decoder passes its target on.
    expect(inputsOf(removeNode(seq2seq(), "dec"), "head")).toEqual(["tgt_emb"]);
  });
});

describe("adding a Slice", () => {
  it("keeps everything until narrowed, also on a connection or loose", () => {
    const inserted = insertOnEdge(mlp(), "Slice", { from: INPUT, to: "fc1", slot: 0 });
    const graph = done(inserted);
    const size = mlp().input_shape[0];
    expect(graph.nodes[0].params).toEqual({ dim: 0, start: 0, length: size });
    const loose = addLoose(mlp(), "Slice");
    expect(loose.graph.nodes.find((n) => n.id === loose.id)!.params).toEqual({ dim: 0, start: 0 });
    const wired = done(connect(loose.graph, INPUT, loose.id));
    expect(wired.nodes.find((n) => n.id === loose.id)!.params.length).toBe(size);
  });
});

describe("sizes filled on connecting", () => {
  const loose = (type: string, set: Record<string, number> = {}) => {
    const { graph, id } = addLoose(load("encoder_decoder"), type);
    return { graph: Object.entries(set).reduce((g, [name, value]) => setSize(g, id, name, value), graph), id };
  };
  const params = (g: Graph, id: string) => g.nodes.find((n) => n.id === id)!.params;

  it("gives a Slice the rest of the dimension after its start", () => {
    const { graph, id } = loose("Slice", { start: 5 });
    expect(params(done(connect(graph, INPUT, id)), id)).toEqual({ dim: 0, start: 5, length: 4 });
    const later = loose("Slice", { dim: 1, start: 2 });
    expect(params(done(connect(later.graph, "src_emb", later.id)), later.id).length).toBe(6);
  });

  it("sizes a Linear for the last dimension of a sequence", () => {
    const { graph, id } = loose("Linear");
    expect(params(done(connect(graph, "dec", id)), id).in_features).toBe(8);
  });

  it("leaves a decoder added to an empty graph to take d_model from its first connection", () => {
    const { graph, id } = addAfter({ name: "M", input_shape: [9], nodes: [] }, "TransformerDecoderLayer", null);
    expect(params(graph, id)).not.toHaveProperty("d_model");
    expect(inputsOf(graph, id)).toEqual([OPEN, OPEN]);
  });
});
