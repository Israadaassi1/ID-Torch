/** The builder's working graph (FR-5.2): edits, connection rules, layout and
 * undo, kept apart from rendering.
 *
 * A Graph is an IR that may be incomplete. Every node lists what it reads
 * (node ids or INPUT), so "nothing" means not connected; a layer with input
 * roles lists one entry per role, OPEN where unfilled. Nodes are kept in
 * topological order, preferring the order they were declared in, so the list
 * view and the saved IR are always declared before use. */

import {
  INPUT,
  MERGE_LAYER_TYPES,
  OPEN,
  defaultParams,
  explicitInputs,
  nextNodeId,
  rolesOf,
  structureProblems,
  walkShapes,
  type IrNode,
  type ModelIr,
  type Params,
} from "./ir";

export type Graph = { name: string; input_shape: number[]; nodes: IrNode[] };
export type Edge = { from: string; to: string; slot: number };
export type Edit = { graph: Graph; error: null } | { graph: null; error: string };

const isMerge = (type: string) => MERGE_LAYER_TYPES.has(type);
const ok = (graph: Graph): Edit => ({ graph, error: null });
const refuse = (error: string): Edit => ({ graph: null, error });
const label = (id: string) => (id === INPUT ? "the model input" : id);
const connected = (n: IrNode) => n.inputs.filter((i) => i !== OPEN);
const openSlots = (roles: readonly string[]) => roles.map(() => OPEN);
export const roleLabel = (role: string) => role[0].toUpperCase() + role.slice(1);

/** "bn, stem", or "target a, memory nothing"; empty when nothing is connected. */
export function readsText(node: IrNode, inputName: string, join: string): string {
  if (connected(node).length === 0) return "";
  const roles = rolesOf(node.type);
  return node.inputs
    .map((i, slot) => {
      const name = i === INPUT ? inputName : i || "nothing";
      return roles ? `${roles[slot]} ${name}` : name;
    })
    .join(join);
}

function sorted(nodes: IrNode[]): IrNode[] {
  const placed = new Set<string>([INPUT]);
  const rest = [...nodes];
  const out: IrNode[] = [];
  while (rest.length) {
    const at = rest.findIndex((n) => n.inputs.every((i) => i === OPEN || placed.has(i)));
    const [node] = rest.splice(Math.max(at, 0), 1);
    placed.add(node.id);
    out.push(node);
  }
  return out;
}

const withNodes = (g: Graph, nodes: IrNode[]): Graph => ({ ...g, nodes: sorted(nodes) });

export function fromIr(ir: ModelIr): Graph {
  return { name: ir.name, input_shape: ir.input_shape, nodes: sorted(explicitInputs(ir.nodes)) };
}

/** Layers nothing reads from. A finished model has exactly one: its output. */
export function sinks(g: Graph): IrNode[] {
  const read = new Set(g.nodes.flatMap((n) => n.inputs));
  return g.nodes.filter((n) => !read.has(n.id));
}

/** Only meaningful to save when `saveProblems` is empty. */
export function toIr(g: Graph): ModelIr {
  const output = sinks(g).at(-1);
  // Every other layer feeds something declared later, so a lone sink sorts last.
  return {
    name: g.name,
    input_shape: g.input_shape,
    nodes: g.nodes.map((n) => ({ ...n, inputs: n.inputs.filter((i) => i !== INPUT && i !== OPEN) })),
    output: output?.id ?? "",
  };
}

export function saveProblems(g: Graph): string[] {
  const problems = structureProblems(toIr(g));
  for (const n of g.nodes) {
    const roles = rolesOf(n.type);
    if (roles) {
      roles.forEach((role, slot) => {
        if (n.inputs[slot] === OPEN) problems.push(`${n.id}: connect the ${role} input.`);
      });
    } else if (isMerge(n.type)) {
      if (n.inputs.length < 2) problems.push(`${n.id}: ${n.type} needs at least 2 inputs.`);
    } else if (n.inputs.length === 0) {
      problems.push(`${n.id} has no input. Connect it or delete it.`);
    }
  }
  const ends = sinks(g);
  if (ends.length > 1) {
    problems.push(
      `Only one layer can be the output, but nothing reads from ${ends.map((n) => n.id).join(", ")}. ` +
        "Connect or delete all but one.",
    );
  }
  return problems;
}

// ── Edits ──────────────────────────────────────────────────────────────────

/** Params that must equal the incoming size. Left out of an unconnected layer
 *  and filled in once something feeds it. */
const INCOMING = new Set([
  "in_features",
  "in_channels",
  "num_features",
  "normalized_shape",
  "num_channels",
  "input_size",
  "embed_dim",
  "d_model",
  "length",
]);

function fillIncoming(g: Graph, wanted: (node: IrNode) => boolean = () => true): Graph {
  let next = g;
  // One node at a time: filling one can make the shape after it known.
  for (let i = 0; i < next.nodes.length; i++) {
    const node = next.nodes[i];
    const source = connected(node)[0];
    if (!source || isMerge(node.type) || !wanted(node)) continue;
    const shape =
      source === INPUT
        ? next.input_shape
        : walkShapes(next.input_shape, next.nodes).nodes.find((n) => n.id === source)?.output_shape;
    if (!shape) continue;
    const defaults = defaultParams(node.type, shape);
    if (node.type === "Slice") {
      // What is left after the start already chosen, not the whole dimension.
      const { dim = 0, start = 0 } = node.params;
      defaults.length = Math.max(1, (shape[Number(dim)] ?? 1) - Number(start));
    }
    const missing = Object.entries(defaults).filter(
      ([name]) => INCOMING.has(name) && node.params[name] === undefined,
    );
    if (missing.length === 0) continue;
    const params = { ...node.params, ...Object.fromEntries(missing) };
    next = { ...next, nodes: next.nodes.map((n) => (n === node ? { ...n, params } : n)) };
  }
  return next;
}

/** `after`, with sizes left open filled in where this edit is what made the
 *  incoming shape known. A size that was cleared by hand stays cleared. */
export function fillOpened(before: Graph, after: Graph): Graph {
  const known = new Set(
    walkShapes(before.input_shape, before.nodes)
      .nodes.filter((n) => n.output_shape !== null)
      .map((n) => n.id),
  );
  known.add(INPUT);
  const was = new Map(before.nodes.map((n) => [n.id, n]));
  return fillIncoming(after, (node) => {
    const old = was.get(node.id);
    return old !== undefined && !known.has(connected(old)[0]);
  });
}

/** The first shape error at one of `ids` that `after` has and `before` didn't.
 *  Errors further down are shown on their layer and block saving, no more. */
function newError(before: Graph, after: Graph, ids: string[]): string | null {
  const old = walkShapes(before.input_shape, before.nodes).errors;
  const now = walkShapes(after.input_shape, after.nodes).errors;
  for (const id of ids) {
    const message = now.get(id);
    if (message && old.get(id) !== message) return message;
  }
  return null;
}

function dependsOn(g: Graph, id: string, ancestor: string): boolean {
  const inputs = new Map(g.nodes.map((n) => [n.id, n.inputs]));
  // Visit each layer once: every skip connection doubles the number of paths.
  const seen = new Set([id]);
  for (const next of seen) for (const i of inputs.get(next) ?? []) seen.add(i);
  return seen.has(ancestor);
}

/** Feed `from` into `to`; with `slot`, in place of that input. */
export function connect(g: Graph, from: string, to: string, slot?: number): Edit {
  const target = g.nodes.find((n) => n.id === to);
  if (!target || (from !== INPUT && !g.nodes.some((n) => n.id === from))) {
    return refuse("That layer no longer exists.");
  }
  if (from === to) return refuse("A layer cannot feed itself.");
  const roles = rolesOf(target.type);
  // A drag names no slot: it takes the first free role.
  const at = slot ?? (roles ? target.inputs.indexOf(OPEN) : target.inputs.length);
  if (roles && at < 0) {
    return refuse(
      `${to} already has a ${roles.join(" and a ")} input. Delete one of those connections first.`,
    );
  }
  if (target.inputs[at] === from) return ok(g);
  const deny = (reason: string) => refuse(roles ? `${roleLabel(roles[at])} input of ${to}: ${reason}` : reason);
  const replace = (inputs: string[]) =>
    withNodes(g, g.nodes.map((n) => (n === target ? { ...n, inputs } : n)));
  const held = target.inputs.indexOf(from);
  if (held >= 0) {
    // Choosing what the other role holds exchanges the two. Nothing new is
    // connected, so it is not refused: errors show on the layer.
    if (roles && slot !== undefined) {
      const swapped = [...target.inputs];
      [swapped[at], swapped[held]] = [from, swapped[at]];
      return ok(fillIncoming(replace(swapped), (n) => n.id === to));
    }
    return deny(`${to} already reads from ${label(from)}${roles ? ` as its ${roles[held]}` : ""}.`);
  }
  if ((isMerge(target.type) || roles) && from === INPUT) {
    return deny(
      `${target.type} cannot read the model input directly. Put an Identity layer after the input and connect that.`,
    );
  }
  if (dependsOn(g, from, to)) return deny(`That would make a loop: ${from} already depends on ${to}.`);
  if (!isMerge(target.type) && !roles && slot === undefined && target.inputs.length > 0) {
    return refuse(
      `${to} takes one input and already reads from ${label(target.inputs[0])}. ` +
        "Delete that connection first, or combine the branches with Add or Concat.",
    );
  }
  const inputs = [...target.inputs];
  inputs[at] = from;
  const after = fillIncoming(replace(inputs));
  const error = newError(g, after, [to]);
  return error ? deny(error) : ok(after);
}

export function disconnect(g: Graph, from: string, to: string): Graph {
  return withNodes(
    g,
    g.nodes.map((n) => {
      if (n.id !== to) return n;
      const inputs = rolesOf(n.type)
        ? n.inputs.map((i) => (i === from ? OPEN : i))
        : n.inputs.filter((i) => i !== from);
      return { ...n, inputs };
    }),
  );
}

const shapeOf = (g: Graph, id: string) =>
  id === INPUT
    ? g.input_shape
    : (walkShapes(g.input_shape, g.nodes).nodes.find((n) => n.id === id)?.output_shape ?? null);

const newId = (g: Graph, type: string) => nextNodeId(type, g.nodes.map((n) => n.id));

/** Starting params when what flows in is not known: sizes that must match it
 *  are left out, to be filled in on connection. */
function openParams(g: Graph, type: string): Params {
  return Object.fromEntries(
    Object.entries(defaultParams(type, g.input_shape)).filter(([name]) => !INCOMING.has(name)),
  );
}

/** Add a layer after `afterId` (or after the output); it takes over that
 *  layer's readers. */
export function addAfter(g: Graph, type: string, afterId: string | null): { graph: Graph; id: string } {
  const anchor = g.nodes.find((n) => n.id === afterId) ?? sinks(g).at(-1);
  const source = anchor?.id ?? INPUT;
  const id = newId(g, type);
  const shape = shapeOf(g, source);
  const roles = rolesOf(type);
  let inputs = anchor || !isMerge(type) ? [source] : [];
  // What it follows becomes the first role; the model input cannot fill one.
  if (roles) inputs = openSlots(roles).map((open, slot) => (slot === 0 && anchor ? source : open));
  const node: IrNode = {
    id,
    type,
    // With no layer before it, a role node has nothing to take its size from.
    params: shape && (anchor || !roles) ? defaultParams(type, shape) : openParams(g, type),
    inputs,
  };
  const nodes = g.nodes.map((n) =>
    anchor ? { ...n, inputs: n.inputs.map((i) => (i === anchor.id ? id : i)) } : n,
  );
  nodes.splice(anchor ? g.nodes.indexOf(anchor) + 1 : nodes.length, 0, node);
  return { graph: withNodes(g, nodes), id };
}

/** Add a layer connected to nothing (dropped on empty canvas). */
export function addLoose(g: Graph, type: string): { graph: Graph; id: string } {
  const id = newId(g, type);
  const node: IrNode = { id, type, params: openParams(g, type), inputs: openSlots(rolesOf(type) ?? []) };
  return { graph: withNodes(g, [...g.nodes, node]), id };
}

/** Splice a layer into a connection, sized to keep what flows through it. */
export function insertOnEdge(g: Graph, type: string, edge: Edge): Edit & { id: string } {
  const id = newId(g, type);
  const roles = rolesOf(type);
  if ((isMerge(type) || roles) && edge.from === INPUT) {
    return {
      ...refuse(`${type} cannot read the model input directly. Put an Identity layer there first.`),
      id,
    };
  }
  const shape = shapeOf(g, edge.from);
  let params: Params = {};
  if (shape) {
    params = defaultParams(type, shape);
    if ("out_channels" in params) params.out_channels = shape[0];
    if ("out_features" in params) params.out_features = shape[0];
  } else {
    params = openParams(g, type);
  }
  const at = g.nodes.findIndex((n) => n.id === edge.to);
  if (!g.nodes[at]?.inputs.includes(edge.from)) {
    return { ...refuse("That connection no longer exists."), id };
  }
  const nodes = g.nodes.map((n) =>
    n.id === edge.to ? { ...n, inputs: n.inputs.map((i) => (i === edge.from ? id : i)) } : n,
  );
  const inputs = roles ? openSlots(roles).map((open, slot) => (slot === 0 ? edge.from : open)) : [edge.from];
  nodes.splice(at, 0, { id, type, params, inputs });
  const after = fillIncoming(withNodes(g, nodes));
  // A reader that was already failing is no worse off for a new message: this is
  // how the Flatten that a Linear asks for gets put in front of it.
  const broken = walkShapes(g.input_shape, g.nodes).errors.has(edge.to);
  const error = newError(g, after, broken ? [id] : [id, edge.to]);
  return { ...(error ? refuse(error) : ok(after)), id };
}

/** Delete a layer, passing its (first) input on to whatever read it. */
export function removeNode(g: Graph, id: string): Graph {
  const gone = g.nodes.find((n) => n.id === id);
  if (!gone) return g;
  const source = gone.inputs[0] === OPEN ? undefined : gone.inputs[0];
  return withNodes(
    g,
    g.nodes
      .filter((n) => n !== gone)
      .map((n) => {
        if (!n.inputs.includes(id)) return n;
        const roles = rolesOf(n.type);
        const heal =
          source !== undefined &&
          !n.inputs.includes(source) &&
          !(source === INPUT && (isMerge(n.type) || roles));
        const gap = roles ? [OPEN] : [];
        return {
          ...n,
          inputs: n.inputs.flatMap((i) => (i !== id ? [i] : heal ? [source] : gap)),
        };
      }),
  );
}

export function renameNode(g: Graph, id: string, next: string): Edit {
  if (next === id) return ok(g);
  if (!next) return refuse("A layer needs an id.");
  if (next === INPUT || g.nodes.some((n) => n.id === next)) {
    return refuse(`Another layer is already called "${next}".`);
  }
  return ok({
    ...g,
    nodes: g.nodes.map((n) => ({
      ...n,
      id: n.id === id ? next : n.id,
      inputs: n.inputs.map((i) => (i === id ? next : i)),
    })),
  });
}

/** True when every layer reads only the one before it, so order is the graph. */
export function isChain(g: Graph): boolean {
  return g.nodes.every(
    (n, i) => !isMerge(n.type) && n.inputs.length === 1 && n.inputs[0] === (g.nodes[i - 1]?.id ?? INPUT),
  );
}

/** Swap a layer with its neighbour. Only chains: in a branched graph the
 *  connections say what runs when, so "move up" has no meaning. */
export function moveNode(g: Graph, id: string, delta: -1 | 1): Graph {
  const i = g.nodes.findIndex((n) => n.id === id);
  const j = i + delta;
  if (!isChain(g) || i < 0 || j < 0 || j >= g.nodes.length) return g;
  const nodes = [...g.nodes];
  [nodes[i], nodes[j]] = [nodes[j], nodes[i]];
  return {
    ...g,
    nodes: nodes.map((n, k) => ({ ...n, inputs: [k === 0 ? INPUT : nodes[k - 1].id] })),
  };
}

/** The [old, new] ids when the only difference in names is one rename. */
export function renamedIn(a: Graph, b: Graph): [string, string] | null {
  if (a.nodes.length !== b.nodes.length) return null;
  const changed = a.nodes.flatMap((n, i) => (n.id === b.nodes[i].id ? [] : [i]));
  if (changed.length !== 1) return null;
  const [from, to] = [a.nodes[changed[0]], b.nodes[changed[0]]];
  const same = from.type === to.type && JSON.stringify(from.params) === JSON.stringify(to.params);
  return same ? [from.id, to.id] : null;
}

// ── Undo / redo ────────────────────────────────────────────────────────────

export type History = { past: Graph[]; present: Graph; future: Graph[]; key: string | null };

export const startHistory = (present: Graph): History => ({ past: [], present, future: [], key: null });

/** Edits sharing a `key` in a row (typing in one field) undo as one step. */
export function record(h: History, present: Graph, key: string | null = null): History {
  if (present === h.present) return h;
  const past = key !== null && key === h.key ? h.past : [...h.past.slice(-99), h.present];
  return { past, present, future: [], key };
}

export function undo(h: History): History {
  const present = h.past.at(-1);
  if (!present) return h;
  return { past: h.past.slice(0, -1), present, future: [h.present, ...h.future], key: null };
}

export function redo(h: History): History {
  const [present, ...future] = h.future;
  if (!present) return h;
  return { past: [...h.past, h.present], present, future, key: null };
}

// ── Layout and hit testing (canvas view state, never saved) ────────────────

export type Point = { x: number; y: number };
export type Positions = Map<string, Point>;

export const NODE_W = 188;
export const NODE_H = 66;
const GAP_X = 36;
const GAP_Y = 52;
const PORT_R = 14;
const EDGE_R = 10;

/** Layered top-down: each layer sits below everything it reads. */
export function layout(g: Graph): Positions {
  const rank = new Map<string, number>([[INPUT, 0]]);
  const rows: string[][] = [[INPUT]];
  for (const n of g.nodes) {
    const r = 1 + Math.max(0, ...n.inputs.map((i) => rank.get(i) ?? 0));
    rank.set(n.id, r);
    (rows[r] ??= []).push(n.id);
  }
  const at: Positions = new Map();
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  rows.forEach((row, r) => {
    // Under the average of what it reads, to keep edges short and uncrossed.
    const wish = (id: string) => {
      const xs = (byId.get(id)?.inputs ?? []).filter((i) => i !== OPEN).map((i) => at.get(i)?.x ?? 0);
      return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
    };
    // Unconnected layers go to the right, so adding one moves nothing else.
    const loose = row.filter((id) => byId.get(id)?.inputs.every((i) => i === OPEN));
    const tied = row.filter((id) => !loose.includes(id)).sort((a, b) => wish(a) - wish(b));
    [...tied, ...loose].forEach((id, i) => {
      const x = (i - (Math.max(tied.length, 1) - 1) / 2) * (NODE_W + GAP_X);
      at.set(id, { x, y: r * (NODE_H + GAP_Y) });
    });
  });
  return at;
}

/** `p`, shifted right until a layer placed there covers no other. */
export function freeSpot(at: Positions, p: Point): Point {
  const taken = [...at.values()].find((q) => Math.abs(q.x - p.x) < NODE_W && Math.abs(q.y - p.y) < NODE_H);
  return taken ? freeSpot(at, { x: taken.x + NODE_W + GAP_X, y: p.y }) : p;
}

export function bounds(at: Positions) {
  const points = [...at.values()];
  const x = Math.min(...points.map((p) => p.x));
  const y = Math.min(...points.map((p) => p.y));
  return {
    x,
    y,
    width: Math.max(...points.map((p) => p.x)) + NODE_W - x,
    height: Math.max(...points.map((p) => p.y)) + NODE_H - y,
  };
}

export const outPort = (p: Point): Point => ({ x: p.x + NODE_W / 2, y: p.y + NODE_H });

export function edges(g: Graph): Edge[] {
  return g.nodes.flatMap((n) =>
    n.inputs.flatMap((from, slot) => (from === OPEN ? [] : [{ from, to: n.id, slot }])),
  );
}

/** Cubic Bézier control points of an edge. */
export function curve(g: Graph, at: Positions, edge: Edge): [Point, Point, Point, Point] {
  const count = g.nodes.find((n) => n.id === edge.to)?.inputs.length ?? 1;
  const to = at.get(edge.to)!;
  const a = outPort(at.get(edge.from)!);
  const b = { x: to.x + (NODE_W * (edge.slot + 1)) / (count + 1), y: to.y };
  const dy = b.y - a.y;
  // A skip connection would run behind the layers it skips, so bow it aside.
  const skips = dy > (NODE_H + GAP_Y) * 1.2 && Math.abs(b.x - a.x) < NODE_W;
  const bend = Math.max(30, Math.min(Math.abs(dy) / 2, 80));
  if (skips) {
    const x = Math.max(a.x, b.x) + NODE_W * 0.85;
    return [a, { x, y: a.y + bend }, { x, y: b.y - bend }, b];
  }
  return [a, { x: a.x, y: a.y + bend }, { x: b.x, y: b.y - bend }, b];
}

export function bezier([a, b, c, d]: [Point, Point, Point, Point], t: number): Point {
  const u = 1 - t;
  const f = (k: "x" | "y") => u * u * u * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t * t * t * d[k];
  return { x: f("x"), y: f("y") };
}

export type Hit = { kind: "out"; id: string } | { kind: "node"; id: string } | { kind: "edge"; edge: Edge };

/** What is under a point, in canvas coordinates. */
export function hitTest(g: Graph, at: Positions, p: Point): Hit | null {
  const ids = [INPUT, ...g.nodes.map((n) => n.id)].reverse(); // topmost first
  for (const id of ids) {
    const port = outPort(at.get(id)!);
    if (Math.hypot(p.x - port.x, p.y - port.y) <= PORT_R) return { kind: "out", id };
  }
  for (const id of ids) {
    const n = at.get(id)!;
    // The margin above covers the input port.
    if (p.x >= n.x && p.x <= n.x + NODE_W && p.y >= n.y - PORT_R && p.y <= n.y + NODE_H) {
      return { kind: "node", id };
    }
  }
  let best: { edge: Edge; d: number } | null = null;
  for (const edge of edges(g)) {
    const points = curve(g, at, edge);
    for (let i = 0; i <= 40; i++) {
      const q = bezier(points, i / 40);
      const d = Math.hypot(p.x - q.x, p.y - q.y);
      if (d <= EDGE_R && (!best || d < best.d)) best = { edge, d };
    }
  }
  return best ? { kind: "edge", edge: best.edge } : null;
}
