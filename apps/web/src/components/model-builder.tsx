"use client";

import { useMutation } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";

import { LayerExplainer } from "@/components/layer-explainer";
import { LiveRegion } from "@/components/live-region";
import { ModelCanvas, shapeLabel, type CanvasHandle } from "@/components/model-canvas";
import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { useAuth } from "@/lib/auth-store";
import { estimateCost, formatBytes, formatFlops } from "@/lib/ir-cost";
import {
  CUSTOM_LAYER_TYPE,
  INPUT,
  LAYER_GROUPS,
  LAYERS,
  MERGE_LAYER_TYPES,
  OPEN,
  customClassName,
  formatParam,
  layerDef,
  parseSize,
  rolesOf,
  setParam,
  walkShapes,
  type IrNode,
  type LayerGroup,
  type ModelIr,
  type ParamDef,
  type ParamValue,
} from "@/lib/ir";
import {
  NODE_H,
  NODE_W,
  addAfter,
  addLoose,
  connect,
  disconnect,
  readsText,
  roleLabel,
  fillOpened,
  freeSpot,
  fromIr,
  insertOnEdge,
  isChain,
  moveNode,
  record,
  redo,
  removeNode,
  renameNode,
  renamedIn,
  saveProblems,
  sinks,
  startHistory,
  toIr,
  undo,
  type Edge,
  type Edit,
  type Graph,
  type History,
  type Positions,
} from "@/lib/ir-graph";
import { useUnsavedGuard } from "@/lib/unsaved";

/** Parse "3, 32, 32" into an input shape; null when it isn't 1–4 positive ints. */
function parseShape(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean).map(Number);
  return parts.length >= 1 && parts.length <= 4 && parts.every((n) => Number.isInteger(n) && n >= 1)
    ? parts
    : null;
}

const NARROW = "(max-width: 767px)";

/** The canvas needs room to drag in; phones get the list. */
function useNarrowScreen() {
  return useSyncExternalStore(
    (notify) => {
      const query = window.matchMedia?.(NARROW);
      query?.addEventListener("change", notify);
      return () => query?.removeEventListener("change", notify);
    },
    () => window.matchMedia?.(NARROW).matches ?? false,
    () => false,
  );
}

const VIEW_KEY = "studio-builder-view";
const nameOf = (id: string) => (id === INPUT ? "the model input" : id);

type PaletteDrag = { type: string; x: number; y: number; edge: Edge | null; reason: string | null };

/** Visual model builder (FR-5.2): build the layer graph as a list or on a
 * canvas, edit parameters and see the tensor shape after every layer as you go.
 * Saving writes a new immutable model version. */
export function ModelBuilder({
  modelId,
  initialIr,
  onSaved,
  onDirtyChange,
}: {
  modelId: string;
  initialIr: ModelIr;
  onSaved: () => void;
  /** Told when unsaved edits appear and disappear, so they are not thrown away. */
  onDirtyChange?: (dirty: boolean) => void;
}) {
  const initial = useMemo(() => fromIr(initialIr), [initialIr]);
  const [history, setHistory] = useState<History>(() => startHistory(initial));
  const graph = history.present;
  const [selected, setSelected] = useState<string | null>(initial.nodes[0]?.id ?? null);
  const [selectedEdge, setSelectedEdge] = useState<Edge | null>(null);
  // Kept for the tab: saving remounts the builder on the new version.
  const [view, setView] = useState<"list" | "canvas">(() =>
    typeof window !== "undefined" && window.sessionStorage.getItem(VIEW_KEY) === "canvas" ? "canvas" : "list",
  );
  const narrow = useNarrowScreen();
  const onCanvas = view === "canvas" && !narrow;
  const [positions, setPositions] = useState<Positions>(new Map());
  const [shapeText, setShapeText] = useState<string | null>(null);
  // Bumped on undo, redo and reset, so fields holding their own text start over.
  const [revision, setRevision] = useState(0);
  // `n` re-announces the same words. A sticky one outlives the next selection:
  // `kept` is the layer that selection was, so its repeat events don't count.
  const [refusal, setRefusal] = useState<
    { text: string; n: number; sticky: boolean; kept?: string | null } | null
  >(null);
  const [said, setSaid] = useState("");
  // What is on the server: the version opened, then whatever was last saved.
  const [baseline, setBaseline] = useState(initial);
  const root = useRef<HTMLDivElement>(null);
  const focusNext = useRef<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [batch, setBatch] = useState(32);
  const [optimizer, setOptimizer] = useState<"adam" | "sgd">("adam");
  const [drag, setDrag] = useState<PaletteDrag | null>(null);
  const canvas = useRef<CanvasHandle>(null);
  const dragged = useRef(false);
  const dragListeners = useRef<AbortController | null>(null);

  const walk = useMemo(() => walkShapes(graph.input_shape, graph.nodes), [graph]);
  const ir = useMemo(() => toIr(graph), [graph]);
  const shapeByNode = new Map(walk.nodes.map((n) => [n.id, n]));
  const ends = sinks(graph);
  const outputShape =
    graph.nodes.length === 0
      ? graph.input_shape
      : ends.length === 1
        ? (shapeByNode.get(ends[0].id)?.output_shape ?? null)
        : null;
  const totalParams = walk.nodes.reduce((sum, n) => sum + (n.param_count ?? 0), 0);
  const complete = walk.nodes.every((n) => n.output_shape !== null);
  const cost = estimateCost(
    ir,
    { nodes: walk.nodes, error: null, total_params: totalParams, output_shape: outputShape, complete },
    { batch, optimizer },
  );
  const problems = useMemo(() => saveProblems(graph), [graph]);
  const dirty = JSON.stringify(graph) !== JSON.stringify(baseline);
  const selectedNode = graph.nodes.find((n) => n.id === selected) ?? null;
  const activeEdge =
    selectedEdge && graph.nodes.some((n) => n.id === selectedEdge.to && n.inputs.includes(selectedEdge.from))
      ? selectedEdge
      : null;
  const chain = isChain(graph);
  const canSave = dirty && problems.length === 0 && walk.errors.size === 0;

  const save = useMutation({
    mutationFn: async (sent: Graph) => {
      const { data, error } = await api.PUT("/api/v1/models/{model_id}/ir", {
        params: { path: { model_id: modelId } },
        body: { ir: toIr(sent) },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (_, sent) => {
      setError(null);
      setBaseline(sent);
      onSaved();
    },
    onError: (e) => setError(errorMessage(e)),
  });

  // The builder is inert while a save is in flight; shortcuts and drags that
  // reach past that change nothing either.
  const frozen = save.isPending;

  function commit(next: Graph, key: string | null = null, say = "") {
    if (frozen) return;
    setHistory((h) => record(h, fillOpened(h.present, next), key));
    setRefusal(null);
    setSaid(say);
  }

  function refuse(text: string, sticky = false) {
    setRefusal((r) => ({ text, sticky, n: (r?.n ?? 0) + 1 }));
    setSaid("");
  }

  /** Apply an edit, or say why not and change nothing. */
  function apply(edit: Edit, say: string) {
    if (edit.error === null) commit(edit.graph, null, say);
    else refuse(edit.error);
  }

  function select(id: string | null) {
    setSelected(id);
    setSelectedEdge(null);
    setRefusal((r) => {
      if (!r?.sticky) return id === selected ? r : null;
      if (r.kept === undefined) return { ...r, kept: id };
      return r.kept === id ? r : null;
    });
    // The next edit is a new undo step, even in the same kind of field.
    setHistory((h) => (h.key === null ? h : { ...h, key: null }));
  }

  function travel(step: (h: History) => History, say: string) {
    if (frozen) return;
    const next = step(history);
    const renamed = renamedIn(history.present, next.present);
    if (renamed) {
      const [from, to] = renamed;
      setSelected((s) => (s === from ? to : s));
      setPositions((p) => new Map([...p].map(([key, value]) => [key === from ? to : key, value])));
    }
    setHistory(next);
    setShapeText(null);
    setRefusal(null);
    setSaid(say);
    setRevision((r) => r + 1);
  }

  /** A deleted layer's place must not pass to a new one given the same id. */
  function forget(id: string) {
    setPositions((p) => {
      const next = new Map(p);
      next.delete(id);
      return next;
    });
  }

  function add(type: string) {
    const result = addAfter(graph, type, selected);
    forget(result.id);
    select(result.id);
    commit(result.graph, null, `Added ${result.id}.`);
  }

  function remove(id: string) {
    const index = graph.nodes.findIndex((n) => n.id === id);
    const next = removeNode(graph, id);
    const neighbour = next.nodes[Math.min(index, next.nodes.length - 1)]?.id ?? null;
    // The button pressed is about to go.
    focusNext.current = onCanvas
      ? `[data-node="${neighbour ?? INPUT}"]`
      : neighbour
        ? `[data-card="${neighbour}"]`
        : "[data-chip]";
    forget(id);
    select(neighbour);
    commit(next, null, `Removed ${id}.`);
  }

  function rename(id: string, next: string) {
    const edit = renameNode(graph, id, next);
    // Sticky: the click that left the field is selecting something else.
    if (edit.error !== null) return refuse(edit.error, true);
    commit(edit.graph, null, `Renamed ${id} to ${next}.`);
    setSelected(next);
    setPositions((p) => new Map([...p].map(([key, value]) => [key === id ? next : key, value])));
  }

  function join(from: string, to: string, slot?: number) {
    const edit = connect(graph, from, to, slot);
    const node = edit.graph?.nodes.find((n) => n.id === to);
    const role = node && rolesOf(node.type)?.[node.inputs.indexOf(from)];
    apply(edit, `Connected ${nameOf(from)} to ${role ? `the ${role} input of ` : ""}${to}.`);
  }

  function unjoin(from: string, to: string) {
    commit(disconnect(graph, from, to), null, `Disconnected ${nameOf(from)} from ${to}.`);
  }

  function drop(type: string, clientX: number, clientY: number) {
    const over = canvas.current?.locate(clientX, clientY);
    if (!over) return;
    if (over.hit?.kind === "edge") {
      const edit = insertOnEdge(graph, type, over.hit.edge);
      if (edit.error !== null) return refuse(edit.error);
      forget(edit.id);
      select(edit.id);
      commit(edit.graph, null, `Added ${edit.id}.`);
      return;
    }
    const result = addLoose(graph, type);
    const spot = freeSpot(over.at, { x: over.point.x - NODE_W / 2, y: over.point.y - NODE_H / 2 });
    select(result.id);
    commit(result.graph, null, `Added ${result.id}.`);
    setPositions((p) => new Map(p).set(result.id, spot));
  }

  // A drag outlives the render it started in: a field can commit, or undo run,
  // before the release.
  const latest = useRef({ graph, drop });
  useEffect(() => {
    latest.current = { graph, drop };
  });

  /** Pointer events rather than HTML drag and drop, which ignores touch. */
  function startDrag(type: string, e: React.PointerEvent) {
    if (e.button !== 0) return;
    dragListeners.current?.abort();
    setDrag(null);
    const pointer = e.pointerId;
    const start = { x: e.clientX, y: e.clientY };
    let moving = false;
    const listeners = new AbortController();
    dragListeners.current = listeners;
    const { signal } = listeners;
    const finish = () => {
      listeners.abort();
      setDrag(null);
    };
    // The click that follows a drag must not add the layer a second time.
    const swallowClick = () => {
      dragged.current = true;
      setTimeout(() => (dragged.current = false));
    };
    window.addEventListener(
      "pointermove",
      (ev) => {
        if (ev.pointerId !== pointer) return;
        if (!moving && Math.hypot(ev.clientX - start.x, ev.clientY - start.y) < 6) return;
        moving = true;
        const hit = canvas.current?.locate(ev.clientX, ev.clientY)?.hit;
        const edge = hit?.kind === "edge" ? hit.edge : null;
        const reason = edge ? insertOnEdge(latest.current.graph, type, edge).error : null;
        setDrag({ type, x: ev.clientX, y: ev.clientY, edge, reason });
      },
      { signal },
    );
    window.addEventListener(
      "pointerup",
      (ev) => {
        if (ev.pointerId !== pointer) return;
        finish();
        if (!moving) return;
        swallowClick();
        latest.current.drop(type, ev.clientX, ev.clientY);
      },
      { signal },
    );
    window.addEventListener("pointercancel", (ev) => ev.pointerId === pointer && finish(), { signal });
    window.addEventListener(
      "keydown",
      (ev) => {
        if (ev.key !== "Escape") return;
        finish();
        // The button is still held; its release must not count as a click.
        if (moving) window.addEventListener("pointerup", swallowClick, { once: true });
      },
      { signal },
    );
  }

  useEffect(() => () => dragListeners.current?.abort(), []);

  useEffect(() => {
    if (focusNext.current === null) return;
    root.current?.querySelector<HTMLElement>(focusNext.current)?.focus();
    focusNext.current = null;
  });

  const report = useRef(onDirtyChange);
  useEffect(() => {
    report.current = onDirtyChange;
  });
  useEffect(() => report.current?.(dirty), [dirty]);
  useEffect(() => () => report.current?.(false), []);
  useUnsavedGuard(dirty);

  const shortcut = useRef<(e: KeyboardEvent) => void>(() => {});
  useEffect(() => {
    shortcut.current = (e) => {
      const key = e.key.toLowerCase();
      if (!(e.ctrlKey || e.metaKey) || (key !== "z" && key !== "y")) return;
      // Text fields and the code editor keep their own undo.
      if ((e.target as Element).closest?.("input, textarea, select, [contenteditable]")) return;
      e.preventDefault();
      const forward = key === "y" || e.shiftKey;
      travel(forward ? redo : undo, forward ? "Redone." : "Undone.");
    };
  });
  useEffect(() => {
    const listen = (e: KeyboardEvent) => shortcut.current(e);
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);

  return (
    <div ref={root} inert={frozen} className="@container flex flex-col gap-4">
      <LiveRegion message={said} />
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2 text-xs text-fg-muted">
          Class name
          <Input
            className="w-44 py-1.5 font-mono"
            value={graph.name}
            onChange={(e) => commit({ ...graph, name: e.target.value }, "name")}
          />
        </label>
        <div className="flex items-center gap-4 text-sm text-fg-secondary">
          <span>
            output{" "}
            <strong className="font-mono text-fg">{shapeLabel(outputShape)}</strong>
          </span>
          <span>
            <strong className="text-fg">{totalParams.toLocaleString()}</strong> parameters
            {/* An incomplete walk means a custom module's weights are not in
                this total, so it is labelled rather than shown as if it were
                the whole model's count. */}
            {!complete && <span className="text-fg-muted"> (known layers only)</span>}
          </span>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <ErrorText>{error}</ErrorText>
          {!narrow && (
            <div role="group" aria-label="Builder view" className="flex gap-1 rounded-lg border border-white/10 p-0.5">
              {(["list", "canvas"] as const).map((v) => (
                <button
                  key={v}
                  aria-pressed={view === v}
                  onClick={() => {
                    setView(v);
                    window.sessionStorage.setItem(VIEW_KEY, v);
                  }}
                  className={`rounded-md px-3 py-1 text-sm capitalize ${
                    view === v ? "bg-primary/15 text-primary" : "text-fg-secondary hover:text-fg"
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          )}
          <Button variant="ghost" onClick={() => travel(undo, "Undone.")} disabled={history.past.length === 0} title="Ctrl+Z">
            Undo
          </Button>
          <Button variant="ghost" onClick={() => travel(redo, "Redone.")} disabled={history.future.length === 0} title="Ctrl+Y">
            Redo
          </Button>
          {dirty && (
            <Button
              variant="ghost"
              onClick={() => {
                select(baseline.nodes[0]?.id ?? null);
                setPositions(new Map());
                travel((h) => record(h, baseline), "Reset.");
              }}
            >
              Reset
            </Button>
          )}
          <Button onClick={() => save.mutate(graph)} disabled={!canSave || save.isPending}>
            {save.isPending ? "Saving…" : "Save as new version"}
          </Button>
        </div>
      </div>

      {cost.perNode.length > 0 && (
        <CostEstimate
          cost={cost}
          batch={batch}
          optimizer={optimizer}
          onBatch={setBatch}
          onOptimizer={setOptimizer}
        />
      )}

      {(walk.errors.size > 0 || problems.length > 0) && (
        <Card className="border-warning/30 p-3 text-sm">
          {[...walk.errors].map(([id, message]) => (
            <p key={id} className="text-danger">
              {message}
            </p>
          ))}
          {problems.map((p) => (
            <p key={p} className="text-warning">
              {p}
            </p>
          ))}
        </Card>
      )}

      <Palette
        onAdd={(type) => !dragged.current && add(type)}
        onDrag={onCanvas ? startDrag : undefined}
      />

      {refusal && (
        <div key={refusal.n}>
          <ErrorText>{refusal.text}</ErrorText>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 @2xl:grid-cols-[minmax(0,1fr)_18rem]">
        <div className="flex min-w-0 flex-col items-stretch">
          <Card className="mb-3 flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
            <span className="text-sm text-fg-secondary">Input</span>
            <label className="flex items-center gap-2 text-xs text-fg-muted">
              shape
              <Input
                className="w-32 py-1 font-mono"
                value={shapeText ?? graph.input_shape.join(", ")}
                aria-invalid={shapeText !== null && parseShape(shapeText) === null}
                onBlur={() => setShapeText(null)}
                onChange={(e) => {
                  setShapeText(e.target.value);
                  const parsed = parseShape(e.target.value);
                  if (parsed) commit({ ...graph, input_shape: parsed }, "shape");
                }}
              />
            </label>
          </Card>
          {graph.nodes.length === 0 && (
            <p className="mb-3 text-center text-sm text-fg-secondary">
              Pick a layer from the palette to start building.
            </p>
          )}
          {onCanvas ? (
            <ModelCanvas
              ref={canvas}
              graph={graph}
              shapes={walk.nodes}
              errors={walk.errors}
              moved={positions}
              selected={selected}
              selectedEdge={activeEdge}
              dropEdge={drag?.edge ?? null}
              dropReason={drag?.reason ?? null}
              onMove={(id, to) => (to ? setPositions((p) => new Map(p).set(id, to)) : forget(id))}
              onSelect={select}
              onSelectEdge={(edge) => {
                select(null);
                setSelectedEdge(edge);
              }}
              onConnect={join}
              tryConnect={(from, to) => connect(graph, from, to).error}
              onDeleteNode={remove}
              onDeleteEdge={(edge) => {
                focusNext.current = `[data-node="${edge.to}"]`;
                unjoin(edge.from, edge.to);
              }}
              onAutoLayout={() => setPositions(new Map())}
            />
          ) : (
            graph.nodes.map((node, i) => (
              <div key={node.id} className="flex flex-col items-stretch">
                {i > 0 && <div className="mx-auto h-3 w-px bg-white/15" />}
                <NodeCard
                  node={node}
                  shape={shapeByNode.get(node.id)?.output_shape ?? null}
                  params={shapeByNode.get(node.id)?.param_count ?? null}
                  failed={walk.errors.has(node.id)}
                  selected={node.id === selected}
                  canMoveUp={chain && i > 0}
                  canMoveDown={chain && i < graph.nodes.length - 1}
                  chain={chain}
                  onSelect={() => select(node.id)}
                  onMove={(d) => commit(moveNode(graph, node.id, d), null, `Moved ${node.id}.`)}
                  onRemove={() => remove(node.id)}
                />
              </div>
            ))
          )}
        </div>

        <Inspector
          key={revision}
          graph={graph}
          node={selectedNode}
          onRename={(next) => selectedNode && rename(selectedNode.id, next)}
          onParam={(name, value) =>
            selectedNode &&
            commit(
              { ...graph, nodes: setParam({ ...graph, output: "" }, selectedNode.id, name, value).nodes },
              `param:${selectedNode.id}:${name}`,
            )
          }
          onConnect={(from, slot) => selectedNode && join(from, selectedNode.id, slot)}
          onDisconnect={(from) => {
            if (!selectedNode) return;
            const slot = selectedNode.inputs.indexOf(from);
            focusNext.current = `select[data-slot="${slot}"]`;
            unjoin(from, selectedNode.id);
          }}
        />
      </div>

      {drag && (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed z-50 rounded-md border border-primary/50 bg-elevated px-2 py-1 font-mono text-xs text-primary"
          style={{ left: drag.x + 12, top: drag.y + 12 }}
        >
          {drag.type}
        </div>
      )}
    </div>
  );
}

function Palette({
  onAdd,
  onDrag,
}: {
  onAdd: (type: string) => void;
  /** Present on the canvas, where a layer can be dragged into place. */
  onDrag?: (type: string, e: React.PointerEvent) => void;
}) {
  const [group, setGroup] = useState<LayerGroup>("Linear");
  return (
    <Card className="flex flex-col gap-2 p-3">
      <div className="flex flex-wrap items-center gap-1">
        <span className="mr-2 text-xs text-fg-muted">
          {onDrag
            ? "Click to add after the selected layer, or drag onto the canvas or a connection"
            : "Add a layer after the selected one"}
        </span>
        {LAYER_GROUPS.map((g) => (
          <button
            key={g}
            aria-pressed={g === group}
            onClick={() => setGroup(g)}
            className={`rounded-md px-2 py-1 text-xs transition-colors ${
              g === group
                ? "bg-primary/15 text-primary"
                : "text-fg-secondary hover:bg-white/5 hover:text-fg"
            }`}
          >
            {g}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {LAYERS.filter((l) => l.group === group).map((l) => (
          <button
            key={l.type}
            data-chip
            onClick={() => onAdd(l.type)}
            onPointerDown={onDrag && ((e) => onDrag(l.type, e))}
            style={onDrag && { touchAction: "none" }}
            className="rounded-md border border-white/10 px-2 py-1 font-mono text-xs text-fg-secondary transition-colors hover:border-primary/40 hover:bg-primary/10 hover:text-primary"
          >
            + {l.type}
          </button>
        ))}
      </div>
    </Card>
  );
}

function NodeCard({
  node,
  shape,
  params,
  failed,
  selected,
  canMoveUp,
  canMoveDown,
  chain,
  onSelect,
  onMove,
  onRemove,
}: {
  node: IrNode;
  shape: number[] | null;
  params: number | null;
  failed: boolean;
  selected: boolean;
  canMoveUp: boolean;
  canMoveDown: boolean;
  chain: boolean;
  onSelect: () => void;
  onMove: (delta: -1 | 1) => void;
  onRemove: () => void;
}) {
  const reads = readsText(node, "input", ", ");
  const icon = "rounded px-1.5 py-0.5 text-xs text-fg-muted hover:bg-white/8 hover:text-fg disabled:opacity-30";
  return (
    <Card
      className={`flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-4 py-2.5 transition-colors ${
        failed ? "border-danger/60" : selected ? "border-primary/60 bg-primary/5" : ""
      }`}
    >
      <button data-card={node.id} onClick={onSelect} className="flex min-w-0 items-center gap-2 text-left">
        <span className="truncate font-mono text-sm text-fg">{node.id}</span>
        <span className="shrink-0 text-xs text-accent">
          {node.type === CUSTOM_LAYER_TYPE ? customClassName(node) : node.type}
        </span>
        {node.type === CUSTOM_LAYER_TYPE && <Badge tone="default">custom module</Badge>}
        {failed && <Badge tone="danger">shape error</Badge>}
        {/* In a chain the order says it; otherwise name the branches. */}
        {!chain && (
          <span className={`truncate text-xs ${reads ? "text-fg-muted" : "text-warning"}`}>
            {reads ? `reads ${reads}` : "not connected"}
          </span>
        )}
      </button>
      <div className="flex shrink-0 items-center gap-3 text-xs text-fg-muted">
        <span className="font-mono">{shape ? shapeLabel(shape) : "—"}</span>
        {params !== null && params > 0 && <span>{params.toLocaleString()}</span>}
        <span className="flex">
          <button className={icon} disabled={!canMoveUp} onClick={() => onMove(-1)} title={chain ? "Move up" : "Branched model: change inputs to reorder"} aria-label={`Move ${node.id} up`}>
            ↑
          </button>
          <button className={icon} disabled={!canMoveDown} onClick={() => onMove(1)} title={chain ? "Move down" : "Branched model: change inputs to reorder"} aria-label={`Move ${node.id} down`}>
            ↓
          </button>
          <button className={`${icon} hover:text-danger`} onClick={onRemove} title="Remove layer" aria-label={`Remove ${node.id}`}>
            ×
          </button>
        </span>
      </div>
    </Card>
  );
}

function Inspector({
  graph,
  node,
  onRename,
  onParam,
  onConnect,
  onDisconnect,
}: {
  graph: Graph;
  node: IrNode | null;
  onRename: (id: string) => void;
  onParam: (name: string, value: ParamValue | undefined) => void;
  onConnect: (from: string, slot?: number) => void;
  onDisconnect: (from: string) => void;
}) {
  const learning = useAuth((s) => s.user?.learning_mode_default ?? false);
  const [explainOpen, setExplainOpen] = useState(false);

  if (!node) {
    return (
      <Card className="p-4 text-sm text-fg-secondary">Select a layer to edit its parameters.</Card>
    );
  }
  const def = layerDef(node.type);
  const showExplainer = learning || explainOpen;

  return (
    <div className="flex flex-col gap-3">
      <Card className="flex flex-col gap-3 p-4">
        <div className="flex items-center justify-between">
          <span className="text-sm font-medium text-fg">{node.type}</span>
          <button
            onClick={() => setExplainOpen((v) => !v)}
            className="text-xs text-accent hover:underline"
            hidden={learning}
          >
            {explainOpen ? "Hide explainer" : "What is this?"}
          </button>
        </div>
        <IdField id={node.id} onRename={onRename} />
        <InputsEditor graph={graph} node={node} onConnect={onConnect} onDisconnect={onDisconnect} />
        {def?.params.map((d) => {
          return (
            <ParamField
              key={`${node.id}:${d.name}`}
              def={d}
              value={node.params[d.name]}
              onChange={(v) => onParam(d.name, v)}
            />
          );
        })}
        {def?.params.length === 0 && (
          <p className="text-xs text-fg-muted">This layer has no parameters.</p>
        )}
      </Card>
      {showExplainer && <LayerExplainer layerType={node.type} />}
    </div>
  );
}

/** Commits on blur or Enter: connections refer to ids, so a half-typed one
 * must not be applied. */
function IdField({ id, onRename }: { id: string; onRename: (next: string) => void }) {
  // Not keyed by id: a remount on rename would drop focus.
  const [state, setState] = useState({ id, draft: id });
  if (state.id !== id) setState({ id, draft: id });
  const draft = state.id === id ? state.draft : id;
  const setDraft = (next: string) => setState({ id, draft: next });
  const commit = () => {
    if (draft !== id) onRename(draft);
    setDraft(id);
  };
  return (
    <label className="flex flex-col gap-1 text-xs text-fg-muted">
      Layer id
      <Input
        className="py-1.5 font-mono"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()}
      />
    </label>
  );
}

/** What the layer reads: the keyboard way to draw and delete connections. */
function InputsEditor({
  graph,
  node,
  onConnect,
  onDisconnect,
}: {
  graph: Graph;
  node: IrNode;
  onConnect: (from: string, slot?: number) => void;
  onDisconnect: (from: string) => void;
}) {
  const merge = MERGE_LAYER_TYPES.has(node.type);
  const roles = rolesOf(node.type);
  const others = graph.nodes.map((n) => n.id).filter((id) => id !== node.id);
  // A merge or a role cannot read the model input, so it is not offered there.
  const options = (merge || roles ? others : [INPUT, ...others]).map((id) => (
    <option key={id} value={id}>
      {id === INPUT ? "model input" : id}
    </option>
  ));
  // One select per input slot, kept mounted as its value changes so focus stays.
  const slots: (string | undefined)[] = merge || roles ? node.inputs : [node.inputs[0]];
  const nameOfSlot = (slot: number) => {
    if (roles) return `${roleLabel(roles[slot])} input of ${node.id}`;
    return merge ? `Input ${slot + 1} of ${node.id}` : `Input of ${node.id}`;
  };
  const select =
    "min-w-0 flex-1 rounded-lg border border-white/10 bg-elevated px-2 py-1 font-mono text-xs text-fg";
  return (
    <fieldset className="flex flex-col gap-1.5 text-xs text-fg-muted">
      <legend className="mb-1">{merge ? "Inputs (in order)" : roles ? "Inputs" : "Input"}</legend>
      {slots.map((from, slot) => (
        <div key={slot} className="flex items-center gap-1">
          {roles && <span className="w-14 shrink-0">{roleLabel(roles[slot])}</span>}
          <select
            data-slot={slot}
            aria-label={nameOfSlot(slot)}
            className={select}
            value={from ?? OPEN}
            onChange={(e) => onConnect(e.target.value, from === undefined ? undefined : slot)}
          >
            {(from === undefined || from === OPEN) && (
              <option value="" disabled>
                Not connected
              </option>
            )}
            {options}
          </select>
          {from !== undefined && from !== OPEN && (
            <button
              type="button"
              aria-label={`Disconnect ${from === INPUT ? "model input" : from} from ${node.id}`}
              className="rounded px-1.5 py-0.5 hover:bg-white/8 hover:text-danger"
              onClick={() => onDisconnect(from)}
            >
              ×
            </button>
          )}
        </div>
      ))}
      {roles && (
        <button
          type="button"
          className="self-start text-accent hover:underline disabled:opacity-30"
          disabled={node.inputs.every((i) => i === OPEN)}
          onClick={() => {
            const slot = node.inputs[0] === OPEN ? 1 : 0;
            onConnect(node.inputs[slot], 1 - slot);
          }}
        >
          Swap {roles.join(" and ")}
        </button>
      )}
      {merge && (
        <select
          key="add"
          data-slot={node.inputs.length}
          aria-label={`Add an input to ${node.id}`}
          className={select}
          value=""
          onChange={(e) => onConnect(e.target.value)}
        >
          <option value="" disabled>
            Add an input…
          </option>
          {options}
        </select>
      )}
    </fieldset>
  );
}

function ParamField({
  def,
  value,
  onChange,
}: {
  def: ParamDef;
  value: ParamValue | undefined;
  onChange: (v: ParamValue | undefined) => void;
}) {
  const label = (
    <span>
      {def.name}
      {def.required && <span className="text-danger"> *</span>}
    </span>
  );

  if (def.kind === "bool") {
    return (
      <label className="flex items-center justify-between text-xs text-fg-muted">
        {label}
        <input
          type="checkbox"
          checked={typeof value === "boolean" ? value : (def.onByDefault ?? false)}
          onChange={(e) => onChange(e.target.checked)}
          className="size-4 accent-primary"
        />
      </label>
    );
  }

  if (def.kind === "choice") {
    return (
      <label className="flex flex-col gap-1 text-xs text-fg-muted">
        {label}
        <select
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
        >
          {def.choices?.map((choice) => (
            <option key={choice}>{choice}</option>
          ))}
        </select>
      </label>
    );
  }

  if (def.kind === "size") {
    return (
      <SizeField def={def} label={label} value={value} onChange={onChange} />
    );
  }

  return (
    <label className="flex flex-col gap-1 text-xs text-fg-muted">
      {label}
      <Input
        type="number"
        className="py-1.5 font-mono"
        step={def.kind === "int" ? 1 : "any"}
        value={typeof value === "number" ? value : ""}
        onChange={(e) => {
          const n = e.target.valueAsNumber;
          onChange(Number.isFinite(n) ? (def.kind === "int" ? Math.trunc(n) : n) : undefined);
        }}
      />
    </label>
  );
}

/** Text field for "int or (h, w)" params; keeps the raw text while it's
 * mid-edit so typing "3," doesn't snap back. */
function SizeField({
  def,
  label,
  value,
  onChange,
}: {
  def: ParamDef;
  label: React.ReactNode;
  value: ParamValue | undefined;
  onChange: (v: number | number[] | undefined) => void;
}) {
  const [text, setText] = useState(formatParam(value as number | number[] | undefined));
  const parsed = parseSize(text);
  return (
    <label className="flex flex-col gap-1 text-xs text-fg-muted">
      {label}
      <Input
        className="py-1.5 font-mono"
        value={text}
        placeholder={def.required ? "3 or 3, 3" : "default"}
        aria-invalid={text !== "" && parsed === null}
        onChange={(e) => {
          setText(e.target.value);
          if (e.target.value.trim() === "") onChange(undefined);
          else {
            const p = parseSize(e.target.value);
            if (p !== null) onChange(p);
          }
        }}
      />
    </label>
  );
}

/** Rough compute and memory cost of the graph as drawn (docs/07-ui-ux-spec.md §4.3).
 * Estimated from layer shapes only; real usage adds framework overhead. */
function CostEstimate({
  cost,
  batch,
  optimizer,
  onBatch,
  onOptimizer,
}: {
  cost: ReturnType<typeof estimateCost>;
  batch: number;
  optimizer: "adam" | "sgd";
  onBatch: (n: number) => void;
  onOptimizer: (o: "adam" | "sgd") => void;
}) {
  const stat = (label: string, value: string, title: string) => (
    <div title={title}>
      <dt className="text-[11px] text-fg-muted">{label}</dt>
      <dd className="font-mono text-sm text-fg">≈ {value}</dd>
    </div>
  );
  return (
    <Card className="flex flex-wrap items-end gap-x-6 gap-y-2 px-4 py-3">
      <dl className="flex flex-wrap gap-x-6 gap-y-2">
        {stat("Forward", formatFlops(cost.flopsPerSample) + " / sample", "Multiply-accumulates count as 2 FLOPs")}
        {stat("Training step", formatFlops(cost.trainFlopsPerSample) + " / sample", "Forward plus a backward pass of about twice the forward cost")}
        {stat(
          "Training memory",
          formatBytes(cost.trainingBytes),
          "Weights, gradients, optimizer state and activations kept for backprop, in float32",
        )}
        {stat("Inference memory", formatBytes(cost.inferenceBytes), "Weights plus the largest layer's input and output for one batch")}
      </dl>
      <div className="ml-auto flex items-end gap-3">
        <label className="flex flex-col gap-0.5 text-[11px] text-fg-muted">
          Batch size
          <Input
            type="number"
            min={1}
            className="py-1 font-mono text-xs"
            style={{ width: "5.5rem" }}
            value={batch}
            onChange={(e) => {
              const n = e.target.valueAsNumber;
              if (Number.isFinite(n)) onBatch(Math.max(1, Math.floor(n)));
            }}
          />
        </label>
        <label className="flex flex-col gap-0.5 text-[11px] text-fg-muted">
          Optimizer
          <select
            value={optimizer}
            onChange={(e) => onOptimizer(e.target.value === "sgd" ? "sgd" : "adam")}
            className="rounded-lg border border-white/10 bg-elevated px-2 py-1 text-xs text-fg"
          >
            <option value="adam">Adam</option>
            <option value="sgd">SGD + momentum</option>
          </select>
        </label>
      </div>
      <p className="basis-full text-[10px] text-fg-muted">
        Estimates from layer shapes (float32); framework overhead is not included.
      </p>
    </Card>
  );
}
