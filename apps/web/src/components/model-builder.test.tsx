// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ModelBuilder } from "@/components/model-builder";
import fixtures from "@/lib/ir.fixtures.json";
import { irFromJson } from "@/lib/ir";
import { bezier, curve, edges, fromIr, layout, NODE_H, NODE_W } from "@/lib/ir-graph";

const put = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { PUT: (...args: unknown[]) => put(...args), GET: vi.fn(async () => ({ data: null })) },
  errorMessage: (e: unknown) => String(e),
}));

beforeEach(() => {
  put.mockResolvedValue({ data: {} });
});
afterEach(() => {
  cleanup();
  sessionStorage.clear();
  put.mockReset();
});

const residual = () => irFromJson(fixtures.valid.residual_add.ir)!;

function show(ir = residual()) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ModelBuilder modelId="m1" initialIr={ir} onSaved={() => {}} />
    </QueryClientProvider>,
  );
}

const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement;
const field = (name: string | RegExp) => screen.getByRole("combobox", { name }) as HTMLSelectElement;
const select = (id: string) => fireEvent.click(button(new RegExp(`^${id}(Conv2d|Add|ReLU|BatchNorm2d)`)));

async function save() {
  fireEvent.click(button("Save as new version"));
  await waitFor(() => expect(put).toHaveBeenCalled());
  return put.mock.calls[0][1].body.ir;
}

describe("list view of a branched model", () => {
  it("shows what each layer reads and will not reorder it", () => {
    show();
    expect(screen.getByText("reads bn, stem")).toBeTruthy();
    expect(button("Move conv up").disabled).toBe(true);
  });

  it("saves an edit with every branch intact", async () => {
    show();
    fireEvent.change(screen.getByRole("textbox", { name: "Class name" }), { target: { value: "Renamed" } });
    expect(await save()).toEqual({ ...residual(), name: "Renamed" });
  });

  it("edits a merge input, keeping the other", async () => {
    show();
    select("add");
    fireEvent.change(field("Input 1 of add"), { target: { value: "conv" } });
    // `bn` is now read by nothing, so it blocks saving until wired or deleted.
    expect(screen.getByText(/nothing reads from bn, act/)).toBeTruthy();
    expect(button("Save as new version").disabled).toBe(true);
    select("bn");
    fireEvent.click(button("Remove bn"));
    expect((await save()).nodes.find((n: { id: string }) => n.id === "add").inputs).toEqual(["conv", "stem"]);
  });

  it("refuses a loop in words and changes nothing; undo restores a delete", () => {
    show();
    select("conv");
    fireEvent.change(field("Input of conv"), { target: { value: "act" } });
    expect(screen.getByRole("alert").textContent).toBe("That would make a loop: act already depends on conv.");
    expect(field("Input of conv").value).toBe("stem");
    expect(button("Undo").disabled).toBe(true);

    fireEvent.click(button("Remove bn"));
    expect(screen.queryByRole("button", { name: "Remove bn" })).toBeNull();
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(button("Remove bn")).toBeTruthy();
    expect(screen.getByText("reads bn, stem")).toBeTruthy();
  });

  it("renames a layer only when the field is left, so connections follow", () => {
    show();
    select("stem");
    const id = screen.getByRole("textbox", { name: "Layer id" });
    fireEvent.change(id, { target: { value: "conv" } });
    expect(screen.getByText("reads bn, stem")).toBeTruthy();
    fireEvent.blur(id);
    expect(screen.getByRole("alert").textContent).toMatch(/already called "conv"/);
    fireEvent.change(id, { target: { value: "first" } });
    fireEvent.blur(id);
    expect(screen.getByText("reads bn, first")).toBeTruthy();
  });
});

describe("canvas pointer events", () => {
  // jsdom has no layout, so the canvas sits at the origin, unzoomed.
  const node = (id: string) => document.querySelector<HTMLButtonElement>(`[data-node="${id}"]`)!;
  const at = (id: string) => ({
    clientX: parseFloat(node(id).style.left) + 20,
    clientY: parseFloat(node(id).style.top) + 20,
    button: 0,
    pointerId: 1,
  });
  const port = (id: string) => ({
    ...at(id),
    clientX: parseFloat(node(id).style.left) + 94,
    clientY: parseFloat(node(id).style.top) + 66,
  });

  beforeEach(() => {
    HTMLElement.prototype.setPointerCapture = () => {};
    show();
    fireEvent.click(button("canvas"));
  });

  // jsdom's pointer events drop coordinates, so send them as mouse events.
  const pointer = (type: string, target: Element, init: object) =>
    fireEvent(target, new MouseEvent(type, { bubbles: true, ...init }));

  it("connects to what is under the release, not to the last thing hovered", () => {
    fireEvent.focus(node("conv"));
    pointer("pointerdown", node("stem"), port("stem"));
    pointer("pointermove", node("act"), at("act"));
    pointer("pointerup", node("conv"), at("conv"));
    expect(screen.getByRole("alert").textContent).toBe("conv already reads from stem.");
  });

  it("keeps a typed layer id when another layer is pressed", () => {
    fireEvent.focus(node("stem"));
    const id = screen.getByRole("textbox", { name: "Layer id" });
    id.focus();
    fireEvent.change(id, { target: { value: "first" } });
    pointer("pointerdown", node("conv"), at("conv"));
    expect(node("first")).toBeTruthy();
    expect(node("conv").getAttribute("aria-pressed")).toBe("true");
  });
});

describe("canvas view", () => {
  const node = (id: string) => document.querySelector<HTMLButtonElement>(`[data-node="${id}"]`)!;

  it("shows every layer with its shape and takes keyboard selection, moves and deletes", () => {
    show();
    fireEvent.click(button("canvas"));
    expect(node("add").getAttribute("aria-label")).toBe("add, Add, output (8, 8, 8), reads bn and stem");

    fireEvent.focus(node("bn"));
    expect(node("bn").getAttribute("aria-pressed")).toBe("true");
    const left = parseFloat(node("bn").style.left);
    fireEvent.keyDown(node("bn"), { key: "ArrowRight" });
    expect(parseFloat(node("bn").style.left)).toBe(left + 16);
    // Position is view state: there is nothing to save.
    expect(button("Save as new version").disabled).toBe(true);

    fireEvent.keyDown(node("bn"), { key: "Delete" });
    expect(node("bn")).toBeNull();
    expect(node("add").getAttribute("aria-label")).toContain("reads conv and stem");
  });
});

// ── Canvas and keyboard interaction ────────────────────────────────────────

const canvasNode = (id: string) => document.querySelector<HTMLButtonElement>(`[data-node="${id}"]`)!;
const viewport = () => screen.getByRole("group", { name: /^Model graph/ });
const LEFT = 1000;

/** jsdom has no layout: give the canvas a box, and map world points into it. */
function openCanvas(ir = residual()) {
  HTMLElement.prototype.setPointerCapture = () => {};
  show(ir);
  fireEvent.click(button("canvas"));
  viewport().getBoundingClientRect = () =>
    ({ left: LEFT, top: 0, right: LEFT + 900, bottom: 900, width: 900, height: 900 }) as DOMRect;
}
const client = (p: { x: number; y: number }) => ({ clientX: p.x + LEFT, clientY: p.y });
const corner = (id: string) => ({
  x: parseFloat(canvasNode(id).style.left),
  y: parseFloat(canvasNode(id).style.top),
});
const inside = (id: string) => client({ x: corner(id).x + 20, y: corner(id).y + 20 });
const outputPort = (id: string) => client({ x: corner(id).x + NODE_W / 2, y: corner(id).y + NODE_H });
const onEdge = (from: string, to: string) => {
  const g = fromIr(residual());
  const edge = edges(g).find((e) => e.from === from && e.to === to)!;
  return client(bezier(curve(g, layout(g), edge), 0.5));
};
function point(type: string, target: Element | Window, at: object = {}, pointerId = 1) {
  const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, ...at });
  Object.defineProperty(event, "pointerId", { value: pointerId });
  fireEvent(target as Element, event);
}
const chip = (type: string) => {
  const group = { ReLU: "Activation", Identity: "Activation" }[type]!;
  fireEvent.click(button(group));
  return button(`+ ${type}`);
};
/** Type a new id and, without leaving the field, start dragging from the palette. */
function renameThenPickUp(from: string, to: string) {
  fireEvent.focus(canvasNode(from));
  const field = screen.getByRole("textbox", { name: "Layer id" });
  field.focus();
  fireEvent.change(field, { target: { value: to } });
  const relu = chip("ReLU");
  point("pointerdown", relu, { clientX: 1, clientY: 1 });
  // What the browser does next, after the handler.
  fireEvent.blur(field);
}

describe("palette drag over a pending rename", () => {
  for (const [where, from, to] of [
    ["a connection out of the renamed layer", "stem", "conv"],
    ["a connection into the renamed layer", "conv", "bn"],
  ] as const) {
    it(`drops onto ${where} with the new name`, () => {
      openCanvas();
      const renamed = where.includes("out of") ? from : to;
      const spot = onEdge(from, to);
      renameThenPickUp(renamed, "first");
      point("pointermove", window, spot);
      point("pointerup", window, spot);
      expect(screen.queryByRole("alert")).toBeNull();
      expect(canvasNode("first")).toBeTruthy();
      expect(canvasNode("re_lu_1")).toBeTruthy();
    });
  }

  it("keeps the new name when dropped on empty canvas, clear of other layers", () => {
    openCanvas();
    renameThenPickUp("stem", "first");
    const spot = inside("conv");
    point("pointermove", window, spot);
    point("pointerup", window, spot);
    expect(canvasNode("first")).toBeTruthy();
    expect(canvasNode("stem")).toBeNull();
    const [a, b] = [corner("re_lu_1"), corner("conv")];
    expect(Math.abs(a.x - b.x) >= NODE_W || Math.abs(a.y - b.y) >= NODE_H).toBe(true);
  });
});

describe("pointers", () => {
  it("drops the wire when its layer is removed mid-drag", () => {
    openCanvas();
    fireEvent.focus(canvasNode("act"));
    fireEvent.click(chip("ReLU"));
    point("pointerdown", viewport(), outputPort("re_lu_1"));
    point("pointermove", viewport(), inside("conv"));
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(canvasNode("re_lu_1")).toBeNull();
    expect(viewport().querySelector("line")).toBeNull();
    point("pointerup", viewport(), inside("conv"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("ignores a second pointer on the canvas", () => {
    openCanvas();
    const before = corner("bn");
    point("pointerdown", viewport(), inside("bn"), 1);
    point("pointerdown", viewport(), inside("conv"), 2);
    point("pointermove", viewport(), client({ x: 600, y: 600 }), 2);
    point("pointerup", viewport(), client({ x: 600, y: 600 }), 2);
    expect(corner("bn")).toEqual(before);
    point("pointermove", viewport(), client({ x: before.x + 70, y: before.y + 20 }), 1);
    expect(corner("bn").x).toBe(before.x + 50);
  });

  it("cancels a node drag with Escape, changing nothing", () => {
    openCanvas();
    const before = corner("bn");
    point("pointerdown", viewport(), inside("bn"));
    point("pointermove", viewport(), client({ x: 600, y: 600 }));
    expect(corner("bn")).not.toEqual(before);
    fireEvent.keyDown(window, { key: "Escape" });
    point("pointermove", viewport(), client({ x: 700, y: 700 }));
    point("pointerup", viewport(), client({ x: 700, y: 700 }));
    expect(corner("bn")).toEqual(before);
  });

  it("cancels a palette drag with Escape, and keeps only one at a time", () => {
    openCanvas();
    const count = () => viewport().querySelectorAll("[data-node]").length;
    const before = count();
    const spot = client({ x: 600, y: 600 });
    const relu = chip("ReLU");
    point("pointerdown", relu, { clientX: 1, clientY: 1 }, 1);
    point("pointermove", window, spot, 1);
    fireEvent.keyDown(window, { key: "Escape" });
    point("pointerup", window, spot, 1);
    expect(count()).toBe(before);

    point("pointerdown", relu, { clientX: 1, clientY: 1 }, 1);
    point("pointerdown", relu, { clientX: 1, clientY: 1 }, 2);
    point("pointermove", window, spot, 2);
    point("pointerup", window, spot, 1);
    point("pointerup", window, spot, 2);
    expect(count()).toBe(before + 1);
  });

  it("lets the page scroll unless zoom is asked for", () => {
    openCanvas();
    const wheel = (init: WheelEventInit) => {
      const event = new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: 100, ...init });
      fireEvent(viewport(), event);
      return event.defaultPrevented;
    };
    expect(wheel({})).toBe(false);
    expect(wheel({ ctrlKey: true })).toBe(true);
    canvasNode("bn").focus();
    expect(wheel({})).toBe(true);
  });

  it("pans to a layer focused while out of view", () => {
    openCanvas();
    viewport().getBoundingClientRect = () =>
      ({ left: LEFT, top: 0, right: LEFT + 400, bottom: 120, width: 400, height: 120 }) as DOMRect;
    const layer = canvasNode("act").parentElement!;
    const before = layer.style.transform;
    fireEvent.focus(canvasNode("act"));
    expect(layer.style.transform).not.toBe(before);
  });
});

describe("keyboard", () => {
  const focused = () => document.activeElement as HTMLElement;
  const announced = () => screen.getAllByRole("status").map((e) => e.textContent).join(" ");
  const card = (id: string) => button(new RegExp(`^${id}(Conv2d|Add|ReLU|BatchNorm2d|Identity)`));

  it("does not offer the model input to a merge layer", () => {
    show();
    select("add");
    expect([...field("Input 1 of add").options].map((o) => o.value)).not.toContain("@input");
  });

  it("keeps focus on the input select through reconnecting, connecting and disconnecting", () => {
    show();
    select("conv");
    const input = field("Input of conv");
    input.focus();
    fireEvent.click(button("Disconnect stem from conv"));
    expect(focused()).toBe(field("Input of conv"));
    fireEvent.change(field("Input of conv"), { target: { value: "stem" } });
    expect(focused()).toBe(field("Input of conv"));
    expect(announced()).toContain("Connected stem to conv.");
    select("add");
    field("Input 1 of add").focus();
    fireEvent.change(field("Input 1 of add"), { target: { value: "conv" } });
    expect(focused()).toBe(field("Input 1 of add"));
  });

  it("keeps focus in the id field on Enter", () => {
    show();
    select("stem");
    const id = screen.getByRole("textbox", { name: "Layer id" });
    id.focus();
    fireEvent.change(id, { target: { value: "first" } });
    fireEvent.keyDown(id, { key: "Enter" });
    expect(focused()).toBe(screen.getByRole("textbox", { name: "Layer id" }));
    expect((focused() as HTMLInputElement).value).toBe("first");
    expect(announced()).toContain("Renamed stem to first.");
  });

  it("moves focus to the neighbour after a delete, in both views", () => {
    show();
    const remove = button("Remove bn");
    remove.focus();
    fireEvent.click(remove);
    expect(focused()).toBe(card("add"));
    expect(announced()).toContain("Removed bn.");
    fireEvent.click(button("canvas"));
    canvasNode("conv").focus();
    fireEvent.keyDown(canvasNode("conv"), { key: "Delete" });
    expect(focused()).toBe(canvasNode("add"));
    expect(canvasNode("add").getAttribute("aria-pressed")).toBe("true");
  });

  it("repeats an identical refusal and clears it on selecting something else", () => {
    show();
    select("conv");
    const loop = () => fireEvent.change(field("Input of conv"), { target: { value: "act" } });
    loop();
    const first = screen.getByRole("alert");
    loop();
    expect(screen.getByRole("alert")).not.toBe(first);
    select("stem");
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("a refused rename", () => {
  it("survives the selection that caused it, not the one after", () => {
    show();
    select("stem");
    const id = screen.getByRole("textbox", { name: "Layer id" });
    fireEvent.change(id, { target: { value: "conv" } });
    fireEvent.blur(id);
    select("bn");
    select("bn");
    expect(screen.getByRole("alert").textContent).toMatch(/already called "conv"/);
    select("add");
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("saving", () => {
  it("keeps the canvas view when the builder is remounted", () => {
    show();
    fireEvent.click(button("canvas"));
    cleanup();
    show();
    expect(button("canvas").getAttribute("aria-pressed")).toBe("true");
  });

  it("takes no edits while the save is pending", async () => {
    put.mockReturnValue(new Promise(() => {}));
    show();
    const name = screen.getByRole("textbox", { name: "Class name" }) as HTMLInputElement;
    fireEvent.change(name, { target: { value: "Renamed" } });
    fireEvent.click(button("Save as new version"));
    await waitFor(() => expect(button("Saving…")).toBeTruthy());
    expect(name.closest("[inert]")).toBeTruthy();
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(name.value).toBe("Renamed");
  });
});

describe("decoder roles in the list view", () => {
  const seq2seq = () => irFromJson(fixtures.valid.encoder_decoder.ir)!;
  const pick = () => fireEvent.click(button(/^decTransformerDecoderLayer/));

  it("labels the inputs Target and Memory and swaps them without deleting the layer", async () => {
    show(seq2seq());
    expect(screen.getByText("reads target tgt_emb, memory enc")).toBeTruthy();
    pick();
    expect(field("Target input of dec").value).toBe("tgt_emb");
    expect(field("Memory input of dec").value).toBe("enc");
    expect(screen.queryByRole("option", { name: "model input" })).toBeNull();
    fireEvent.click(button("Swap target and memory"));
    expect(field("Target input of dec").value).toBe("enc");
    expect(field("Memory input of dec").value).toBe("tgt_emb");
    expect((await save()).nodes.find((n: { id: string }) => n.id === "dec").inputs).toEqual(["enc", "tgt_emb"]);
  });

  it("leaves Target open when it is disconnected, and reconnects it from its select", () => {
    show(seq2seq());
    pick();
    fireEvent.click(button("Disconnect tgt_emb from dec"));
    expect(field("Target input of dec").value).toBe("");
    expect(field("Memory input of dec").value).toBe("enc");
    expect(button("Save as new version").disabled).toBe(true);
    fireEvent.change(field("Target input of dec"), { target: { value: "tgt_emb" } });
    expect(screen.getByRole("status", { name: "" }).textContent).toContain("Connected tgt_emb to the target input of dec");
  });
});

describe("decoder roles on the canvas", () => {
  const node = (id: string) => document.querySelector<HTMLButtonElement>(`[data-node="${id}"]`)!;
  const at = (id: string, dx = 20, dy = 20) => ({
    clientX: parseFloat(node(id).style.left) + dx,
    clientY: parseFloat(node(id).style.top) + dy,
    button: 0,
    pointerId: 1,
  });
  const pointer = (type: string, target: Element, init: object) =>
    fireEvent(target, new MouseEvent(type, { bubbles: true, ...init }));
  const labels = () => [...document.querySelectorAll("svg text")].map((t) => t.textContent);

  beforeEach(() => {
    HTMLElement.prototype.setPointerCapture = () => {};
    show(irFromJson(fixtures.valid.encoder_decoder.ir)!);
    fireEvent.click(button("canvas"));
  });

  it("labels the two connections and says what the layer reads in each role", () => {
    expect(labels()).toEqual(["target", "memory"]);
    expect(node("dec").getAttribute("aria-label")).toContain("reads target tgt_emb and memory enc");
  });

  it("drops a drag into the free role and says which one while dragging", () => {
    fireEvent.focus(node("dec"));
    fireEvent.click(button("Disconnect tgt_emb from dec"));
    expect(labels()).toEqual(["memory"]);
    pointer("pointerdown", node("tgt_emb"), at("tgt_emb", 94, 66));
    pointer("pointermove", node("dec"), at("dec"));
    expect(screen.getByText(/to the target input of dec/)).toBeTruthy();
    pointer("pointerup", node("dec"), at("dec"));
    expect(field("Target input of dec").value).toBe("tgt_emb");
    expect(field("Memory input of dec").value).toBe("enc");
  });
});

describe("an option that is not given", () => {
  const on = (name: RegExp) => (screen.getByRole("checkbox", { name }) as HTMLInputElement).checked;
  const ir = (type: string, params: Record<string, number>) => ({
    name: "M", input_shape: [8], output: "a", nodes: [{ id: "a", type, params, inputs: ["input"] }],
  });

  it("shows what PyTorch does without it, and can be turned off", async () => {
    show(irFromJson(ir("Linear", { in_features: 8, out_features: 2 }))!);
    fireEvent.click(button(/^aLinear/));
    expect(on(/^bias/)).toBe(true);
    fireEvent.click(screen.getByRole("checkbox", { name: /^bias/ }));
    expect(on(/^bias/)).toBe(false);
    expect((await save()).nodes[0].params).toEqual({ in_features: 8, out_features: 2, bias: false });
  });
});

describe("a pretrained backbone", () => {
  it("offers its networks and saves the choice", async () => {
    show(irFromJson(fixtures.valid.backbone_frozen.ir)!);
    fireEvent.click(button(/^backbonePretrainedBackbone/));
    expect([...field(/^name/).options].map((o) => o.value)).toEqual(["resnet18", "resnet50"]);
    fireEvent.click(screen.getByRole("checkbox", { name: /^trainable/ }));
    expect((await save()).nodes[0].params).toEqual({ name: "resnet18", trainable: true });
  });

  it("flags the layer after it when the network's size changes", () => {
    show(irFromJson(fixtures.valid.backbone_frozen.ir)!);
    fireEvent.click(button(/^backbonePretrainedBackbone/));
    fireEvent.change(field(/^name/), { target: { value: "resnet50" } });
    expect(button("Save as new version").disabled).toBe(true);
    expect(screen.getAllByText(/in_features=512 but the incoming feature size is 2048/).length).toBeGreaterThan(0);
  });
});
