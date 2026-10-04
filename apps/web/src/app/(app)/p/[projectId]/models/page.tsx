"use client";

import Editor from "@monaco-editor/react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";

import { commentsQueryKey, CommentsThread, fetchComments } from "@/components/comments";
import { LayerExplainer } from "@/components/layer-explainer";
import { LiveRegion } from "@/components/live-region";
import { ModelBuilder } from "@/components/model-builder";
import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { irFromJson, type ModelIr } from "@/lib/ir";
import { resolveSelection, type Pick } from "@/lib/selection";
import { studioSocket } from "@/lib/ws";

type ShapeReport = {
  input_shape: number[];
  nodes: { id: string; type: string; output_shape: number[]; param_count: number }[];
  output_shape: number[];
  total_params: number;
};

export default function ModelsPage() {
  // useSearchParams needs a Suspense boundary or the production build fails.
  return (
    <Suspense>
      <ModelsWorkspace />
    </Suspense>
  );
}

function ModelsWorkspace() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  // `?model=<id>` (from a plan step's link) selects a model until the user picks another.
  const modelFromUrl = useSearchParams().get("model");
  const [pick, setPick] = useState<Pick | null>(null);
  const selectedModel = resolveSelection(modelFromUrl, pick);
  const setSelectedModel = (id: string) => setPick({ id, urlAtPick: modelFromUrl });

  useEffect(() => {
    return studioSocket.subscribe(`project:${projectId}`, (envelope) => {
      if (envelope.event.startsWith("model.")) {
        void queryClient.invalidateQueries({ queryKey: ["models", projectId] });
        void queryClient.invalidateQueries({ queryKey: ["model-versions"] });
      }
    });
  }, [projectId, queryClient]);

  const models = useQuery({
    queryKey: ["models", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/models", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const active = models.data?.find((m) => m.id === selectedModel) ?? models.data?.[0] ?? null;

  return (
    <div className="mx-auto flex max-w-6xl gap-6">
      <aside className="w-64 shrink-0">
        <ModelList
          projectId={projectId}
          models={models.data ?? []}
          activeId={active?.id ?? null}
          onSelect={setSelectedModel}
        />
      </aside>
      {/* A `div`, not `main`: the app shell (`layout.tsx`) already owns the
          page's one `<main>` landmark. */}
      <div className="min-w-0 flex-1">
        {active ? (
          <ModelDetail
            key={active.id}
            projectId={projectId}
            modelId={active.id}
            name={active.name}
            task={active.task}
          />
        ) : (
          <Card className="p-10 text-center text-sm text-fg-secondary">
            Create a model from a template to get started.
          </Card>
        )}
      </div>
    </div>
  );
}

/** One entry per template registered in mlmodels/templates.py — the task it
 * implies and the numeric params its build_template() branch accepts. */
const TEMPLATES = {
  image_classification_cnn: {
    label: "Image classifier (CNN)",
    task: "image_classification" as const,
    params: [{ key: "num_classes", label: "Classes", default: 10 }],
  },
  tabular_mlp: {
    label: "Tabular MLP",
    task: "tabular_classification" as const,
    params: [
      { key: "num_features", label: "Features", default: 20 },
      { key: "num_outputs", label: "Outputs", default: 2 },
    ],
  },
  text_classification_transformer: {
    label: "Text classifier (Transformer)",
    task: "text_classification" as const,
    params: [
      { key: "vocab_size", label: "Vocab size", default: 5000 },
      { key: "seq_len", label: "Sequence length", default: 32 },
      { key: "num_classes", label: "Classes", default: 2 },
      { key: "embed_dim", label: "Embedding dim", default: 64 },
      { key: "nhead", label: "Attention heads", default: 4 },
    ],
  },
} satisfies Record<
  string,
  { label: string; task: string; params: { key: string; label: string; default: number }[] }
>;
type TemplateName = keyof typeof TEMPLATES;

function ModelList({
  projectId,
  models,
  activeId,
  onSelect,
}: {
  projectId: string;
  models: { id: string; name: string; task: string }[];
  activeId: string | null;
  onSelect: (id: string) => void;
}) {
  const queryClient = useQueryClient();
  const [creating, setCreating] = useState(false);
  const [template, setTemplate] = useState<TemplateName>("image_classification_cnn");
  const [error, setError] = useState<string | null>(null);
  const [announce, setAnnounce] = useState("");
  const spec = TEMPLATES[template];

  const create = useMutation({
    mutationFn: async (form: FormData) => {
      const templateParams = Object.fromEntries(
        spec.params.map((p) => [p.key, Number(form.get(p.key) ?? p.default)]),
      );
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/models", {
        params: { path: { project_id: projectId } },
        body: {
          name: String(form.get("name")),
          task: spec.task,
          template,
          template_params: templateParams,
        },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data, form) => {
      setCreating(false);
      setError(null);
      setAnnounce(`Created model ${String(form.get("name"))}.`);
      void queryClient.invalidateQueries({ queryKey: ["models", projectId] });
      onSelect(data.ml_model_id);
    },
    onError: (err) => setError(errorMessage(err)),
  });

  return (
    <div className="flex flex-col gap-3">
      <LiveRegion message={announce} />
      <div className="flex items-center justify-between">
        <h1 className="text-sm font-semibold text-fg">Models</h1>
        <Button variant="ghost" onClick={() => setCreating((v) => !v)}>
          {creating ? "×" : "+"}
        </Button>
      </div>
      {creating && (
        <form
          className="flex flex-col gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate(new FormData(e.currentTarget));
          }}
        >
          <Input name="name" placeholder="Model name" required autoFocus />
          <select
            value={template}
            onChange={(e) => setTemplate(e.target.value as TemplateName)}
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
          >
            {Object.entries(TEMPLATES).map(([key, t]) => (
              <option key={key} value={key}>
                {t.label}
              </option>
            ))}
          </select>
          <div className="grid grid-cols-2 gap-2">
            {spec.params.map((p) => (
              <label key={p.key} className="flex flex-col gap-1 text-xs text-fg-muted">
                {p.label}
                <Input name={p.key} type="number" defaultValue={p.default} min={1} />
              </label>
            ))}
          </div>
          <Button type="submit" disabled={create.isPending}>
            Create
          </Button>
          <ErrorText>{error}</ErrorText>
        </form>
      )}
      <ul className="flex flex-col gap-1">
        {models.map((m) => (
          <li key={m.id}>
            <button
              onClick={() => onSelect(m.id)}
              className={`flex w-full flex-col rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                m.id === activeId
                  ? "bg-primary/15 text-primary"
                  : "text-fg-secondary hover:bg-white/5 hover:text-fg"
              }`}
            >
              <span className="truncate">{m.name}</span>
              <span className="text-xs text-fg-muted">{m.task.replaceAll("_", " ")}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function ModelDetail({
  projectId,
  modelId,
  name,
  task,
}: {
  projectId: string;
  modelId: string;
  name: string;
  task: string;
}) {
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<"code" | "structure" | "builder">("code");
  const [selectedVersion, setSelectedVersion] = useState<string | null>(null);

  const versions = useQuery({
    queryKey: ["model-versions", modelId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/models/{model_id}/versions", {
        params: { path: { model_id: modelId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const active =
    versions.data?.find((v) => v.id === selectedVersion) ?? versions.data?.[0] ?? null;

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <h2 className="text-lg font-semibold text-fg">{name}</h2>
        <Badge>{task.replaceAll("_", " ")}</Badge>
        {active && (
          <Badge tone={active.ir ? "success" : "warning"}>
            {active.ir ? "synced" : "custom code"}
          </Badge>
        )}
      </div>

      <div className="flex items-center justify-between">
        <div className="flex flex-wrap gap-2">
          {versions.data?.map((v) => (
            <button
              key={v.id}
              onClick={() => setSelectedVersion(v.id)}
              className={`rounded-lg border px-3 py-1 text-sm transition-colors ${
                v.id === active?.id
                  ? "border-primary/50 bg-primary/10 text-fg"
                  : "border-white/10 text-fg-secondary hover:bg-white/5"
              }`}
            >
              v{v.version}
            </button>
          ))}
        </div>
        <div className="flex gap-1 rounded-lg border border-white/10 p-0.5">
          {(["code", "structure", "builder"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`rounded-md px-3 py-1 text-sm capitalize transition-colors ${
                tab === t ? "bg-primary/15 text-primary" : "text-fg-secondary hover:text-fg"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      {active && tab === "code" && (
        <CodeTab
          projectId={projectId}
          modelId={modelId}
          versionId={active.id}
          onSaved={() => {
            void queryClient.invalidateQueries({ queryKey: ["model-versions", modelId] });
            setSelectedVersion(null); // jump to the newest version
          }}
        />
      )}
      {active && tab === "structure" && (
        <StructureTab report={active.shape_report as ShapeReport | null} />
      )}
      {active && tab === "builder" && (
        <BuilderTab
          key={active.id}
          modelId={modelId}
          name={name}
          ir={irFromJson(active.ir)}
          onSaved={() => {
            void queryClient.invalidateQueries({ queryKey: ["model-versions", modelId] });
            setSelectedVersion(null); // jump to the newest version
          }}
        />
      )}
    </div>
  );
}

function CodeTab({
  projectId,
  modelId,
  versionId,
  onSaved,
}: {
  projectId: string;
  modelId: string;
  versionId: string;
  onSaved: () => void;
}) {
  const [buffer, setBuffer] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cursorLine, setCursorLine] = useState(1);
  const [openLine, setOpenLine] = useState<number | null>(null);

  const files = useQuery({
    queryKey: ["model-files", versionId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/model-versions/{version_id}/files", {
        params: { path: { version_id: versionId } },
      });
      if (error) throw error;
      return data.files;
    },
  });

  // Shares the CommentsThread panel's own query key, so this list and the
  // open thread below read from one cache entry — no extra network round trip.
  const comments = useQuery({
    queryKey: commentsQueryKey(projectId, "code_file", versionId),
    queryFn: () => fetchComments(projectId, "code_file", versionId),
  });
  const commentedLines = Array.from(
    new Set(
      (comments.data ?? [])
        .filter((c) => c.parent_id === null && c.anchor?.file === "model.py")
        .map((c) => c.anchor?.line)
        .filter((line): line is number => typeof line === "number"),
    ),
  ).sort((a, b) => a - b);

  const save = useMutation({
    mutationFn: async (content: string) => {
      const { data, error } = await api.PUT("/api/v1/models/{model_id}/code", {
        params: { path: { model_id: modelId } },
        body: { files: [{ path: "model.py", content }] },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: () => {
      setError(null);
      setBuffer(null);
      onSaved();
    },
    onError: (err) => setError(errorMessage(err)),
  });

  const source = buffer ?? files.data?.["model.py"] ?? "";
  const dirty = buffer !== null && buffer !== files.data?.["model.py"];

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center justify-between border-b border-white/8 px-4 py-2">
        <span className="font-mono text-xs text-fg-secondary">model.py</span>
        <div className="flex items-center gap-3">
          <ErrorText>{error}</ErrorText>
          <Button
            onClick={() => save.mutate(source)}
            disabled={!dirty || save.isPending}
          >
            {save.isPending ? "Saving…" : "Save as new version"}
          </Button>
        </div>
      </div>
      <Editor
        height="480px"
        language="python"
        theme="vs-dark"
        value={source}
        onChange={(value) => setBuffer(value ?? "")}
        onMount={(editor) => {
          setCursorLine(editor.getPosition()?.lineNumber ?? 1);
          editor.onDidChangeCursorPosition((e) => setCursorLine(e.position.lineNumber));
        }}
        options={{
          minimap: { enabled: false },
          fontSize: 13,
          scrollBeyondLastLine: false,
          fontFamily: "var(--font-jetbrains), monospace",
        }}
      />

      <div className="flex flex-wrap items-center gap-2 border-t border-white/8 px-4 py-2">
        <button
          className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5"
          onClick={() => setOpenLine(cursorLine)}
        >
          Comment on line {cursorLine}
        </button>
        {commentedLines.map((line) => (
          <button
            key={line}
            onClick={() => setOpenLine(line)}
            className={`rounded-full border px-2 py-0.5 font-mono text-[11px] transition-colors ${
              openLine === line
                ? "border-primary/50 bg-primary/10 text-primary"
                : "border-white/10 text-fg-secondary hover:bg-white/5"
            }`}
          >
            L{line}
          </button>
        ))}
      </div>

      {openLine !== null && (
        <div className="border-t border-white/8 px-4 py-2">
          <CommentsThread
            projectId={projectId}
            targetType="code_file"
            targetId={versionId}
            anchor={{ file: "model.py", line: openLine }}
          />
        </div>
      )}
    </Card>
  );
}

function BuilderTab({
  modelId,
  name,
  ir,
  onSaved,
}: {
  modelId: string;
  name: string;
  ir: ModelIr | null;
  onSaved: () => void;
}) {
  // Custom-code versions have no IR; offer a blank graph. Saving creates a
  // new version, so the custom-code one is never overwritten.
  const initial: ModelIr = ir ?? {
    name: name.replace(/[^A-Za-z0-9_]/g, "_").replace(/^(\d)/, "_$1") || "Model",
    input_shape: [20],
    nodes: [],
    output: "",
  };
  return (
    <div className="flex flex-col gap-3">
      {!ir && (
        <Card className="p-3 text-sm text-fg-secondary">
          This version is custom code outside the supported layer set, so there is no graph to
          edit. You can start a new visual graph — saving creates a new version and keeps the
          code version.
        </Card>
      )}
      <ModelBuilder modelId={modelId} initialIr={initial} onSaved={onSaved} />
    </div>
  );
}

function StructureTab({ report }: { report: ShapeReport | null }) {
  const [selectedLayer, setSelectedLayer] = useState<string | null>(null);
  if (!report) {
    return (
      <Card className="p-8 text-center text-sm text-fg-secondary">
        This version is custom code outside the supported layer set — no
        structure diagram is available. The model still runs.
      </Card>
    );
  }
  return (
    <div className="flex flex-col gap-4">
      <div className="flex gap-6 text-sm text-fg-secondary">
        <span>
          input <strong className="font-mono text-fg">({report.input_shape.join(", ")})</strong>
        </span>
        <span>
          output <strong className="font-mono text-fg">({report.output_shape.join(", ")})</strong>
        </span>
        <span>
          <strong className="text-fg">{report.total_params.toLocaleString()}</strong> parameters
        </span>
      </div>
      <p className="text-xs text-fg-muted">Click a layer to see what it does.</p>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
        <div className="flex flex-col items-stretch gap-0">
          {report.nodes.map((node, i) => (
            <div key={node.id} className="flex flex-col items-center">
              {i > 0 && <div className="h-4 w-px bg-white/15" />}
              <button
                onClick={() =>
                  setSelectedLayer((cur) => (cur === node.type ? null : node.type))
                }
                className="w-full text-left"
              >
                <Card
                  className={`flex w-full items-center justify-between px-4 py-2.5 transition-colors hover:border-accent/40 ${
                    selectedLayer === node.type ? "border-accent/60" : ""
                  }`}
                >
                  <div>
                    <span className="font-mono text-sm text-fg">{node.id}</span>
                    <span className="ml-2 text-xs text-accent">{node.type}</span>
                  </div>
                  <div className="flex items-center gap-4 text-xs text-fg-muted">
                    <span className="font-mono">({node.output_shape.join(", ")})</span>
                    {node.param_count > 0 && (
                      <span>{node.param_count.toLocaleString()} params</span>
                    )}
                  </div>
                </Card>
              </button>
            </div>
          ))}
        </div>
        {selectedLayer && <LayerExplainer layerType={selectedLayer} />}
      </div>
    </div>
  );
}
