"use client";

/** The graph view of the model builder (FR-5.2): pan, zoom, drag layers and
 * draw connections. All graph rules live in lib/ir-graph.ts; positions here are
 * view state and never reach the IR. The list view is the screen-reader way to
 * do the same edits. */

import { useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";

import { INPUT, OPEN, customClassName, rolesOf, CUSTOM_LAYER_TYPE, type NodeShape } from "@/lib/ir";
import {
  NODE_H,
  NODE_W,
  bezier,
  bounds,
  curve,
  edges,
  hitTest,
  layout,
  outPort,
  readsText,
  type Edge,
  type Graph,
  type Hit,
  type Point,
  type Positions,
} from "@/lib/ir-graph";

export type CanvasHandle = {
  /** What is under a screen point, or null when it is outside the canvas. */
  locate: (clientX: number, clientY: number) => { point: Point; hit: Hit | null; at: Positions } | null;
};

export const shapeLabel = (s: number[] | null) => (s === null ? "unknown" : `(${s.join(", ")})`);

type View = { x: number; y: number; k: number };
type Drag = { pointer: number; start: Point; moved: boolean } & (
  | { kind: "pan"; view: View }
  | { kind: "node"; id: string; offset: Point; before: Point | null }
  | { kind: "connect"; from: string }
);
type Wire = { from: string; to: Point; target: string | null; reason: string | null };

const clampZoom = (k: number) => Math.min(2, Math.max(0.2, k));
const sameEdge = (a: Edge | null, b: Edge) => a !== null && a.to === b.to && a.from === b.from;

export function ModelCanvas({
  ref,
  graph,
  shapes,
  errors,
  moved,
  selected,
  selectedEdge,
  dropEdge,
  dropReason,
  onMove,
  onSelect,
  onSelectEdge,
  onConnect,
  tryConnect,
  onDeleteNode,
  onDeleteEdge,
  onAutoLayout,
}: {
  ref: React.Ref<CanvasHandle>;
  graph: Graph;
  shapes: NodeShape[];
  errors: Map<string, string>;
  moved: Positions;
  selected: string | null;
  selectedEdge: Edge | null;
  dropEdge: Edge | null;
  dropReason: string | null;
  /** `null` puts the layer back under automatic layout. */
  onMove: (id: string, to: Point | null) => void;
  onSelect: (id: string | null) => void;
  onSelectEdge: (edge: Edge) => void;
  onConnect: (from: string, to: string) => void;
  tryConnect: (from: string, to: string) => string | null;
  onDeleteNode: (id: string) => void;
  onDeleteEdge: (edge: Edge) => void;
  onAutoLayout: () => void;
}) {
  const viewport = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);
  const [view, setView] = useState<View>({ x: 0, y: 0, k: 1 });
  const [wire, setWire] = useState<Wire | null>(null);

  const at = useMemo(() => {
    const positions = layout(graph);
    for (const [id, p] of moved) if (positions.has(id)) positions.set(id, p);
    return positions;
  }, [graph, moved]);

  const toWorld = (clientX: number, clientY: number): Point => {
    const rect = viewport.current!.getBoundingClientRect();
    return { x: (clientX - rect.left - view.x) / view.k, y: (clientY - rect.top - view.y) / view.k };
  };

  useImperativeHandle(ref, () => ({
    locate(clientX, clientY) {
      const rect = viewport.current?.getBoundingClientRect();
      if (!rect) return null;
      if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) return null;
      const point = toWorld(clientX, clientY);
      return { point, hit: hitTest(graph, at, point), at };
    },
  }));

  function fit(positions: Positions) {
    const rect = viewport.current?.getBoundingClientRect();
    if (!rect?.width) return;
    const box = bounds(positions);
    // Skip connections bow out to the side of the layers.
    const bows = edges(graph).map((e) => bezier(curve(graph, positions, e), 0.5).x);
    const width = Math.max(box.x + box.width, ...bows) - box.x;
    const k = clampZoom(Math.min(1, (rect.width - 40) / width, (rect.height - 40) / box.height));
    setView({ x: (rect.width - width * k) / 2 - box.x * k, y: 20 - box.y * k, k });
  }

  const zoom = (factor: number, centre?: Point) => {
    const rect = viewport.current!.getBoundingClientRect();
    const c = centre ?? { x: rect.width / 2, y: rect.height / 2 };
    setView((v) => {
      const k = clampZoom(v.k * factor);
      return { k, x: c.x - ((c.x - v.x) * k) / v.k, y: c.y - ((c.y - v.y) * k) / v.k };
    });
  };

  /** Pan so that a layer reached by keyboard can be seen. */
  function reveal(p: Point) {
    const rect = viewport.current?.getBoundingClientRect();
    if (!rect?.width) return;
    const shift = (from: number, size: number, room: number) =>
      from < 12 ? 12 - from : from + size > room - 12 ? room - 12 - size - from : 0;
    setView((v) => {
      const dx = shift(v.x + p.x * v.k, NODE_W * v.k, rect.width);
      const dy = shift(v.y + p.y * v.k, NODE_H * v.k, rect.height);
      return dx || dy ? { ...v, x: v.x + dx, y: v.y + dy } : v;
    });
  }

  /** Abandon the drag in progress, leaving everything as it was. */
  function cancel() {
    const d = drag.current;
    drag.current = null;
    setWire(null);
    if (!d?.moved) return;
    if (d.kind === "pan") setView(d.view);
    else if (d.kind === "node") onMove(d.id, d.before);
  }

  const cancelRef = useRef(cancel);
  const fitRef = useRef(fit);
  const zoomRef = useRef(zoom);
  useEffect(() => {
    cancelRef.current = cancel;
    fitRef.current = fit;
    zoomRef.current = zoom;
  });
  const initial = useRef(at);
  useEffect(() => {
    const el = viewport.current!;
    const frame = requestAnimationFrame(() => fitRef.current(initial.current));
    // React's onWheel is passive, so it could not stop the page scrolling.
    const wheel = (e: WheelEvent) => {
      // Otherwise the page scrolls, past a canvas that would trap it.
      if (!e.ctrlKey && !e.metaKey && !el.contains(document.activeElement)) return;
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      zoomRef.current(Math.exp(-e.deltaY * 0.0015), { x: e.clientX - rect.left, y: e.clientY - rect.top });
    };
    el.addEventListener("wheel", wheel, { passive: false });
    const escape = (e: KeyboardEvent) => e.key === "Escape" && cancelRef.current();
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("keydown", escape);
      cancelAnimationFrame(frame);
      el.removeEventListener("wheel", wheel);
    };
  }, []);

  // Undo or Delete can take away the layer being dragged.
  useEffect(() => {
    const d = drag.current;
    if (d && d.kind !== "pan" && !at.has(d.kind === "node" ? d.id : d.from)) drag.current = null;
  }, [at]);
  if (wire && !at.has(wire.from)) setWire(null);
  const live = wire && at.has(wire.from) ? wire : null;

  function down(e: React.PointerEvent) {
    // One drag at a time: further fingers or buttons are ignored.
    if (drag.current || e.button !== 0 || (e.target as Element).closest("[data-canvas-control]")) return;
    // Let a field being typed in commit first: selecting another layer below
    // unmounts it before the browser would blur it.
    const focused = document.activeElement as HTMLElement | null;
    if (focused && !viewport.current!.contains(focused)) focused.blur();
    const point = toWorld(e.clientX, e.clientY);
    const press = { pointer: e.pointerId, start: { x: e.clientX, y: e.clientY }, moved: false };
    const hit = hitTest(graph, at, point);
    e.currentTarget.setPointerCapture(e.pointerId);
    if (!hit) {
      drag.current = { ...press, kind: "pan", view };
    } else if (hit.kind === "out") {
      drag.current = { ...press, kind: "connect", from: hit.id };
    } else if (hit.kind === "node") {
      const p = at.get(hit.id)!;
      const offset = { x: point.x - p.x, y: point.y - p.y };
      drag.current = { ...press, kind: "node", id: hit.id, offset, before: moved.get(hit.id) ?? null };
      // Pressing the selected layer again must not reselect it by an id the
      // blur above may just have renamed.
      if (hit.id !== selected) onSelect(hit.id === INPUT ? null : hit.id);
    } else {
      onSelectEdge(hit.edge);
    }
  }

  /** The layer a connection from `from` would land on. */
  function targetAt(from: string, point: Point): string | null {
    const hit = hitTest(graph, at, point);
    return hit && hit.kind !== "edge" && hit.id !== INPUT && hit.id !== from ? hit.id : null;
  }

  function move(e: React.PointerEvent) {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointer) return;
    // A few pixels of jitter is a click, not a drag.
    if (!d.moved && Math.hypot(e.clientX - d.start.x, e.clientY - d.start.y) < 4) return;
    d.moved = true;
    const point = toWorld(e.clientX, e.clientY);
    if (d.kind === "pan") {
      setView({ ...d.view, x: d.view.x + e.clientX - d.start.x, y: d.view.y + e.clientY - d.start.y });
    } else if (!at.has(d.kind === "node" ? d.id : d.from)) {
      drag.current = null; // renamed or deleted since the press
    } else if (d.kind === "node") {
      onMove(d.id, { x: point.x - d.offset.x, y: point.y - d.offset.y });
    } else {
      const over = targetAt(d.from, point);
      setWire({
        from: d.from,
        to: point,
        target: over,
        reason: over === null ? null : over === wire?.target ? wire.reason : tryConnect(d.from, over),
      });
    }
  }

  function up(e: React.PointerEvent) {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointer) return;
    drag.current = null;
    setWire(null);
    if (d.kind === "connect") {
      // From the release itself: `wire` may be a render behind.
      const target = d.moved && at.has(d.from) ? targetAt(d.from, toWorld(e.clientX, e.clientY)) : null;
      if (!d.moved) onSelect(d.from === INPUT ? null : d.from);
      else if (target) onConnect(d.from, target);
    } else if (d.kind === "pan" && !d.moved) {
      onSelect(null);
    }
  }

  /** For a layer with input roles, the one a drop would fill. */
  function targetName(id: string) {
    const node = graph.nodes.find((n) => n.id === id);
    const role = node && rolesOf(node.type)?.[node.inputs.indexOf(OPEN)];
    return role ? `the ${role} input of ${id}` : id;
  }

  const shapeById = new Map(shapes.map((s) => [s.id, s]));
  const outShape = (id: string) => (id === INPUT ? graph.input_shape : (shapeById.get(id)?.output_shape ?? null));
  const reason = live?.reason ?? dropReason;
  const status = reason
    ? reason
    : live
      ? `Connecting the output of ${live.from === INPUT ? "the input" : live.from} ${shapeLabel(outShape(live.from))}${
          live.target ? ` to ${targetName(live.target)}` : ""
        }`
      : "";

  const path = (edge: Edge) => {
    const [a, b, c, d] = curve(graph, at, edge);
    return {
      line: `M ${a.x} ${a.y} C ${b.x} ${b.y} ${c.x} ${c.y} ${d.x} ${d.y}`,
      head: `M ${d.x - 4} ${d.y - 6} L ${d.x} ${d.y} L ${d.x + 4} ${d.y - 6}`,
      end: d,
    };
  };
  const role = (edge: Edge) => rolesOf(graph.nodes.find((n) => n.id === edge.to)!.type)?.[edge.slot];

  const control =
    "rounded-md border border-white/10 bg-elevated px-2 py-1 text-xs text-fg-secondary hover:text-fg";

  return (
    <div className="flex flex-col gap-2">
      <div
        ref={viewport}
        role="group"
        tabIndex={-1}
        aria-label="Model graph. Tab moves between layers, arrow keys move the selected layer, Delete removes it. Edit connections under Inputs."
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={(e) => drag.current?.pointer === e.pointerId && cancel()}
        // `clip`, not `hidden`: a focused layer must not scroll the box under the hit testing.
        className="relative h-[30rem] touch-pan-y select-none overflow-clip rounded-xl border border-white/8 bg-surface"
      >
        <div
          className="absolute left-0 top-0 origin-top-left"
          style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.k})` }}
        >
          <svg className="absolute left-0 top-0 overflow-visible" width="1" height="1" aria-hidden="true" fill="none">
            {edges(graph).map((edge) => {
              const d = path(edge);
              const active = sameEdge(selectedEdge, edge) || sameEdge(dropEdge, edge);
              return (
                <g
                  key={`${edge.from}>${edge.to}`}
                  data-edge={`${edge.from}>${edge.to}`}
                  className={active ? (dropReason ? "stroke-danger" : "stroke-primary") : "stroke-white/30"}
                  strokeWidth={active ? 3 : 1.5}
                >
                  <path d={d.line} />
                  <path d={d.head} />
                  {role(edge) && (
                    <text x={d.end.x + 6} y={d.end.y - 8} stroke="none" className="fill-fg-muted text-[10px]">
                      {role(edge)}
                    </text>
                  )}
                </g>
              );
            })}
            {live && (
              <line
                x1={outPort(at.get(live.from)!).x}
                y1={outPort(at.get(live.from)!).y}
                x2={live.to.x}
                y2={live.to.y}
                className={live.reason ? "stroke-danger" : "stroke-primary"}
                strokeWidth={2}
                strokeDasharray="5 4"
              />
            )}
          </svg>
          {[INPUT, ...graph.nodes.map((n) => n.id)].map((id) => {
            const node = graph.nodes.find((n) => n.id === id);
            const p = at.get(id)!;
            const type = !node ? "" : node.type === CUSTOM_LAYER_TYPE ? customClassName(node) : node.type;
            const params = shapeById.get(id)?.param_count;
            const error = errors.get(id);
            const summary = `${shapeLabel(outShape(id))}${params ? ` · ${params.toLocaleString()} params` : ""}`;
            return (
              <button
                key={id}
                type="button"
                data-node={id}
                aria-pressed={node ? selected === id : undefined}
                aria-label={
                  node
                    ? `${id}, ${type}, output ${summary}, reads ${
                        readsText(node, "the input", " and ") || "nothing"
                      }${error ? `, ${error}` : ""}`
                    : `Input ${summary}`
                }
                title={error}
                onClick={() => onSelect(node ? id : null)}
                onFocus={() => {
                  onSelect(node ? id : null);
                  if (!drag.current) reveal(p);
                }}
                onKeyDown={(e) => {
                  const step = { ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16] }[e.key];
                  if (step) {
                    e.preventDefault();
                    const next = { x: p.x + step[0], y: p.y + step[1] };
                    onMove(id, next);
                    reveal(next);
                  } else if (node && (e.key === "Delete" || e.key === "Backspace")) {
                    e.preventDefault();
                    onDeleteNode(id);
                  }
                }}
                style={{ left: p.x, top: p.y, width: NODE_W, height: NODE_H }}
                className={`absolute flex cursor-grab touch-none flex-col justify-center gap-0.5 rounded-lg border bg-elevated px-3 text-left ${
                  error || live?.target === id && live.reason
                    ? "border-danger"
                    : live?.target === id || selected === id
                      ? "border-primary"
                      : "border-white/15"
                }`}
              >
                <span className="flex w-full items-baseline gap-2">
                  <span className="truncate font-mono text-sm text-fg">{node ? id : "Input"}</span>
                  <span className="truncate text-xs text-accent">{type}</span>
                </span>
                <span className="truncate font-mono text-[11px] text-fg-muted">{summary}</span>
              </button>
            );
          })}
          {[INPUT, ...graph.nodes.map((n) => n.id)].map((id) => {
            const port = outPort(at.get(id)!);
            return (
              <span
                key={id}
                aria-hidden="true"
                // The area around the dot takes touch drags instead of scrolling the page.
                className="absolute flex size-7 -translate-x-1/2 -translate-y-1/2 touch-none items-center justify-center"
                style={{ left: port.x, top: port.y }}
              >
                <span className="size-3 rounded-full border border-primary bg-surface" />
              </span>
            );
          })}
        </div>
        <div data-canvas-control className="absolute right-2 top-2 flex gap-1">
          <button type="button" className={control} aria-label="Zoom out" onClick={() => zoom(1 / 1.25)}>
            −
          </button>
          <button type="button" className={control} aria-label="Zoom in" onClick={() => zoom(1.25)}>
            +
          </button>
          <button type="button" className={control} onClick={() => fit(at)}>
            Fit
          </button>
          <button
            type="button"
            className={control}
            onClick={() => {
              onAutoLayout();
              fit(layout(graph));
            }}
          >
            Auto layout
          </button>
        </div>
        {selectedEdge && (
          <button
            data-canvas-control
            type="button"
            className={`${control} absolute bottom-2 right-2 hover:text-danger`}
            onClick={() => onDeleteEdge(selectedEdge)}
          >
            Delete connection {selectedEdge.from === INPUT ? "input" : selectedEdge.from} → {selectedEdge.to}
          </button>
        )}
      </div>
      <p className="text-[11px] text-fg-muted">
        Drag the background to pan. Ctrl or Cmd with the wheel zooms; so does the wheel once the graph has focus.
      </p>
      <p role="status" className={`min-h-4 text-xs ${reason ? "text-danger" : "text-fg-muted"}`}>
        {status}
      </p>
    </div>
  );
}
