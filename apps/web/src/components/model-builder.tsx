"use client";

import { useMutation } from "@tanstack/react-query";
import { useMemo, useState } from "react";

import { LayerExplainer } from "@/components/layer-explainer";
import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { useAuth } from "@/lib/auth-store";
import { estimateCost, formatBytes, formatFlops } from "@/lib/ir-cost";
import {
  CUSTOM_LAYER_TYPE,
  LAYER_GROUPS,
  LAYERS,
  customClassName,
  formatParam,
  inferShapes,
  insertLayer,
  layerDef,
  moveLayer,
  parseSize,
  removeLayer,
  renameLayer,
  setParam,
  structureProblems,
  type IrNode,
  type LayerGroup,
  type ModelIr,
  type ParamDef,
} from "@/lib/ir";

const shapeLabel = (s: number[] | null) => (s === null ? "unknown" : `(${s.join(", ")})`);

/** Parse "3, 32, 32" into an input shape; null when it isn't 1–4 positive ints. */
function parseShape(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean).map(Number);
  return parts.length >= 1 && parts.length <= 4 && parts.every((n) => Number.isInteger(n) && n >= 1)
    ? parts
    : null;
}

/** Visual model builder (FR-5.2): stack layers, edit their parameters and see
 * the tensor shape after every layer as you go. Sequential graphs only (v1);
 * saving writes a new immutable model version. */
export function ModelBuilder({
  modelId,
  initialIr,
  onSaved,
}: {
  modelId: string;
  initialIr: ModelIr;
  onSaved: () => void;
}) {
  const [ir, setIr] = useState<ModelIr>(initialIr);
  const [selected, setSelected] = useState<string | null>(initialIr.nodes[0]?.id ?? null);
  const [shapeText, setShapeText] = useState(initialIr.input_shape.join(", "));
  const [error, setError] = useState<string | null>(null);
  const [batch, setBatch] = useState(32);
  const [optimizer, setOptimizer] = useState<"adam" | "sgd">("adam");

  const shapes = useMemo(() => inferShapes(ir), [ir]);
  const cost = useMemo(() => estimateCost(ir, shapes, { batch, optimizer }), [ir, shapes, batch, optimizer]);
  const problems = useMemo(() => structureProblems(ir), [ir]);
  const dirty = JSON.stringify(ir) !== JSON.stringify(initialIr);
  const shapeByNode = new Map(shapes.nodes.map((n) => [n.id, n]));
  const selectedNode = ir.nodes.find((n) => n.id === selected) ?? null;
  const canSave = dirty && problems.length === 0 && shapes.error === null;

  const save = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.PUT("/api/v1/models/{model_id}/ir", {
        params: { path: { model_id: modelId } },
        body: { ir },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: () => {
      setError(null);
      onSaved();
    },
    onError: (e) => setError(errorMessage(e)),
  });

  function add(type: string) {
    const result = insertLayer(ir, type, selected);
    setIr(result.ir);
    setSelected(result.id);
  }

  function remove(id: string) {
    const index = ir.nodes.findIndex((n) => n.id === id);
    const next = removeLayer(ir, id);
    setIr(next);
    setSelected(next.nodes[Math.min(index, next.nodes.length - 1)]?.id ?? null);
  }

  function rename(id: string, next: string) {
    setIr(renameLayer(ir, id, next));
    setSelected(next);
  }

  return (
    <div className="@container flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2 text-xs text-fg-muted">
          Class name
          <Input
            className="w-44 py-1.5 font-mono"
            value={ir.name}
            onChange={(e) => setIr({ ...ir, name: e.target.value })}
          />
        </label>
        <div className="flex items-center gap-4 text-sm text-fg-secondary">
          <span>
            output{" "}
            <strong className="font-mono text-fg">{shapeLabel(shapes.output_shape)}</strong>
          </span>
          <span>
            <strong className="text-fg">{shapes.total_params.toLocaleString()}</strong> parameters
            {/* An incomplete walk means a custom module's weights are not in
                this total, so it is labelled rather than shown as if it were
                the whole model's count. */}
            {!shapes.complete && <span className="text-fg-muted"> (known layers only)</span>}
          </span>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <ErrorText>{error}</ErrorText>
          {dirty && (
            <Button
              variant="ghost"
              onClick={() => {
                setIr(initialIr);
                setShapeText(initialIr.input_shape.join(", "));
                setSelected(initialIr.nodes[0]?.id ?? null);
              }}
            >
              Reset
            </Button>
          )}
          <Button onClick={() => save.mutate()} disabled={!canSave || save.isPending}>
            {save.isPending ? "Saving…" : "Save as new version"}
          </Button>
        </div>
      </div>

      {shapes.nodes.length > 0 && (
        <CostEstimate
          cost={cost}
          batch={batch}
          optimizer={optimizer}
          onBatch={setBatch}
          onOptimizer={setOptimizer}
        />
      )}

      {(shapes.error || problems.length > 0) && (
        <Card className="border-warning/30 p-3 text-sm">
          {shapes.error && <p className="text-danger">{shapes.error.message}</p>}
          {problems.map((p) => (
            <p key={p} className="text-warning">
              {p}
            </p>
          ))}
        </Card>
      )}

      <Palette onAdd={add} />

      <div className="grid grid-cols-1 gap-4 @2xl:grid-cols-[minmax(0,1fr)_18rem]">
        <div className="flex min-w-0 flex-col items-stretch">
          <Card className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
            <span className="text-sm text-fg-secondary">Input</span>
            <label className="flex items-center gap-2 text-xs text-fg-muted">
              shape
              <Input
                className="w-32 py-1 font-mono"
                value={shapeText}
                aria-invalid={parseShape(shapeText) === null}
                onChange={(e) => {
                  setShapeText(e.target.value);
                  const parsed = parseShape(e.target.value);
                  if (parsed) setIr({ ...ir, input_shape: parsed });
                }}
              />
            </label>
          </Card>
          {ir.nodes.length === 0 && (
            <Card className="mt-3 p-8 text-center text-sm text-fg-secondary">
              Pick a layer from the palette to start building.
            </Card>
          )}
          {ir.nodes.map((node, i) => (
            <div key={node.id} className="flex flex-col items-stretch">
              <div className="mx-auto h-3 w-px bg-white/15" />
              <NodeCard
                node={node}
                shape={shapeByNode.get(node.id)?.output_shape ?? null}
                params={shapeByNode.get(node.id)?.param_count ?? null}
                failed={shapes.error?.nodeId === node.id}
                selected={node.id === selected}
                isFirst={i === 0}
                isLast={i === ir.nodes.length - 1}
                onSelect={() => setSelected(node.id)}
                onMove={(d) => setIr(moveLayer(ir, node.id, d))}
                onRemove={() => remove(node.id)}
              />
            </div>
          ))}
        </div>

        <Inspector
          node={selectedNode}
          onRename={(next) => selectedNode && rename(selectedNode.id, next)}
          onParam={(name, value) => selectedNode && setIr(setParam(ir, selectedNode.id, name, value))}
        />
      </div>
    </div>
  );
}

function Palette({ onAdd }: { onAdd: (type: string) => void }) {
  const [group, setGroup] = useState<LayerGroup>("Linear");
  return (
    <Card className="flex flex-col gap-2 p-3">
      <div className="flex flex-wrap items-center gap-1">
        <span className="mr-2 text-xs text-fg-muted">Add a layer after the selected one</span>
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
            onClick={() => onAdd(l.type)}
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
  isFirst,
  isLast,
  onSelect,
  onMove,
  onRemove,
}: {
  node: IrNode;
  shape: number[] | null;
  params: number | null;
  failed: boolean;
  selected: boolean;
  isFirst: boolean;
  isLast: boolean;
  onSelect: () => void;
  onMove: (delta: -1 | 1) => void;
  onRemove: () => void;
}) {
  const icon = "rounded px-1.5 py-0.5 text-xs text-fg-muted hover:bg-white/8 hover:text-fg disabled:opacity-30";
  return (
    <Card
      className={`flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-4 py-2.5 transition-colors ${
        failed ? "border-danger/60" : selected ? "border-primary/60 bg-primary/5" : ""
      }`}
    >
      <button onClick={onSelect} className="flex min-w-0 items-center gap-2 text-left">
        <span className="truncate font-mono text-sm text-fg">{node.id}</span>
        <span className="shrink-0 text-xs text-accent">
          {node.type === CUSTOM_LAYER_TYPE ? customClassName(node) : node.type}
        </span>
        {node.type === CUSTOM_LAYER_TYPE && <Badge tone="default">custom module</Badge>}
        {failed && <Badge tone="danger">shape error</Badge>}
      </button>
      <div className="flex shrink-0 items-center gap-3 text-xs text-fg-muted">
        <span className="font-mono">{shape ? shapeLabel(shape) : "—"}</span>
        {params !== null && params > 0 && <span>{params.toLocaleString()}</span>}
        <span className="flex">
          <button className={icon} disabled={isFirst} onClick={() => onMove(-1)} title="Move up" aria-label={`Move ${node.id} up`}>
            ↑
          </button>
          <button className={icon} disabled={isLast} onClick={() => onMove(1)} title="Move down" aria-label={`Move ${node.id} down`}>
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
  node,
  onRename,
  onParam,
}: {
  node: IrNode | null;
  onRename: (id: string) => void;
  onParam: (name: string, value: number | boolean | number[] | undefined) => void;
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
        <label className="flex flex-col gap-1 text-xs text-fg-muted">
          Layer id
          <Input
            className="py-1.5 font-mono"
            value={node.id}
            onChange={(e) => onRename(e.target.value)}
          />
        </label>
        {def?.params.map((d) => {
          // Bound before the JSX so the typeof check actually narrows: no
          // ParamKind renders a string editor, so a string-valued param
          // (the Custom node's class_name) has no field to fill.
          const raw = node.params[d.name];
          return (
            <ParamField
              key={`${node.id}:${d.name}`}
              def={d}
              value={typeof raw === "string" ? undefined : raw}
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

function ParamField({
  def,
  value,
  onChange,
}: {
  def: ParamDef;
  value: number | boolean | number[] | undefined;
  onChange: (v: number | boolean | number[] | undefined) => void;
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
          checked={typeof value === "boolean" ? value : false}
          onChange={(e) => onChange(e.target.checked)}
          className="size-4 accent-primary"
        />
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
  value: number | boolean | number[] | undefined;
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
