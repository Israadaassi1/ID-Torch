"use client";

import Editor, { type OnMount } from "@monaco-editor/react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { zipSync } from "fflate";
import { useParams, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useRef, useState } from "react";

import { commentsQueryKey, CommentsThread, fetchComments } from "@/components/comments";
import { AiCodeEdit } from "@/components/ai-code-edit";
import { LayerExplainer } from "@/components/layer-explainer";
import { LiveRegion } from "@/components/live-region";
import { ModelBuilder } from "@/components/model-builder";
import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorDetails, errorMessage } from "@/lib/api/client";
import {
  layerTypeAtLine,
  modelCodeDiagnostics,
  type CodeDiagnostic,
} from "@/lib/code-diagnostics";
import { irFromJson, type ModelIr } from "@/lib/ir";
import { resolveSelection, type Pick } from "@/lib/selection";
import { mayLeave, useUnsavedGuard } from "@/lib/unsaved";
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
    <div className="@container">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 lg:@2xl:flex-row">
        <aside className="lg:@2xl:w-64 lg:@2xl:shrink-0">
          <ModelList
            projectId={projectId}
            models={models.data ?? []}
            activeId={active?.id ?? null}
            onSelect={(id) => {
              if (id === active?.id || mayLeave()) setSelectedModel(id);
            }}
          />
        </aside>
        {/* A `div`, not `main`: the app shell (`layout.tsx`) already owns the
            page's one `<main>` landmark. */}
        <div className="min-w-0 lg:@2xl:flex-1">
          {active ? (
            <ModelDetail
              key={active.id}
              projectId={projectId}
              modelId={active.id}
              name={active.name}
              task={active.task}
              // Unsaved builder edits stay on their model.
              onUnsaved={(dirty) => dirty && setSelectedModel(active.id)}
            />
          ) : (
            <Card className="p-10 text-center text-sm text-fg-secondary">
              Create a model from a template to get started.
            </Card>
          )}
        </div>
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
  image_classification_resnet18: {
    label: "Image classifier (pretrained ResNet-18)",
    task: "image_classification" as const,
    hint: "Starts from ImageNet weights and trains only the last layer. The best start for a few hundred photos.",
    params: [{ key: "num_classes", label: "Classes", default: 10 }],
  },
  image_classification_resnet50: {
    label: "Image classifier (pretrained ResNet-50)",
    task: "image_classification" as const,
    hint: "As ResNet-18, but larger and about twice as slow. Starts from ImageNet weights and trains only the last layer.",
    params: [{ key: "num_classes", label: "Classes", default: 10 }],
  },
  audio_classification_cnn: {
    // A log-mel spectrogram CNN; 101 frames is 1 s at the trainer's 10 ms hop.
    label: "Audio classifier (CNN)",
    task: "audio_classification" as const,
    params: [
      { key: "num_classes", label: "Classes", default: 10 },
      { key: "n_mels", label: "Mel bands", default: 64 },
      { key: "frames", label: "Frames (10 ms each)", default: 101 },
    ],
  },
  segmentation_fcn: {
    label: "Segmentation (FCN)",
    task: "segmentation" as const,
    hint: "Trained from scratch, no pretrained weights. Needs a zip with images/ and masks/.",
    params: [{ key: "num_classes", label: "Classes", default: 2 }],
  },
  object_detection_grid: {
    label: "Object detector (grid)",
    task: "object_detection" as const,
    hint: "Trained from scratch, no pretrained weights. Needs images and a COCO annotations.json.",
    params: [{ key: "num_classes", label: "Classes", default: 3 }],
  },
  tabular_mlp: {
    label: "Tabular MLP",
    task: "tabular_classification" as const,
    params: [
      { key: "num_features", label: "Features", default: 20 },
      { key: "num_outputs", label: "Outputs", default: 2 },
    ],
  },
  tabular_regression_mlp: {
    label: "Tabular regression MLP",
    task: "tabular_regression" as const,
    params: [
      { key: "num_features", label: "Features", default: 20 },
      { key: "num_targets", label: "Targets", default: 1 },
    ],
  },
  seq2seq_transformer: {
    label: "Text to text (encoder-decoder)",
    task: "seq2seq" as const,
    hint: "Needs a CSV with a source and a target text column.",
    params: [
      { key: "vocab_size", label: "Vocab size", default: 5000 },
      { key: "src_len", label: "Source length", default: 32 },
      { key: "tgt_len", label: "Target length", default: 32 },
      { key: "embed_dim", label: "Embedding dim", default: 128 },
      { key: "nhead", label: "Attention heads", default: 4 },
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
  {
    label: string;
    task: string;
    hint?: string;
    params: { key: string; label: string; default: number }[];
  }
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
          {"hint" in spec && <p className="text-xs text-fg-muted">{spec.hint}</p>}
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
      <ul className="flex flex-col gap-1 max-h-48 overflow-y-auto lg:@2xl:max-h-none lg:@2xl:overflow-visible">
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
  onUnsaved,
}: {
  projectId: string;
  modelId: string;
  name: string;
  task: string;
  onUnsaved: (dirty: boolean) => void;
}) {
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<"code" | "structure" | "builder" | "project">("code");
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

  // While the builder holds unsaved edits, its version stays put.
  const [editing, setEditing] = useState<{ id: string; newest: string } | null>(null);
  const active =
    versions.data?.find((v) => v.id === (editing?.id ?? selectedVersion)) ?? versions.data?.[0] ?? null;
  const latest = versions.data?.[0];
  const newer = editing && latest && latest.id !== editing.newest ? latest : null;
  const leave = () => {
    if (!mayLeave()) return false;
    setEditing(null);
    return true;
  };

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3 flex-wrap">
        <h2 className="text-lg font-semibold text-fg min-w-0 break-words">{name}</h2>
        <Badge>{task.replaceAll("_", " ")}</Badge>
        {active && (
          <Badge tone={active.ir ? "success" : "warning"}>
            {active.ir ? "synced" : "custom code"}
          </Badge>
        )}
      </div>

      <div className="flex items-center justify-between flex-wrap gap-2">
        <div className="flex flex-wrap gap-2">
          {versions.data?.map((v) => (
            <button
              key={v.id}
              // The code tab keeps its draft when the version changes.
              onClick={() =>
                (v.id === active?.id || tab === "code" || leave()) && setSelectedVersion(v.id)
              }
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
          {(["code", "structure", "builder", "project"] as const).map((t) => (
            <button
              key={t}
              onClick={() => t !== tab && leave() && setTab(t)}
              className={`rounded-md px-3 py-1 text-sm capitalize transition-colors ${
                tab === t ? "bg-primary/15 text-primary" : "text-fg-secondary hover:text-fg"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      {newer && (
        <Card className="flex flex-wrap items-center justify-between gap-2 border-warning/30 p-3 text-sm">
          <p role="status">
            v{newer.version} was saved while you were editing. Your unsaved changes are kept.
          </p>
          <Button variant="ghost" onClick={() => leave() && setSelectedVersion(null)}>
            Load v{newer.version}
          </Button>
        </Card>
      )}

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
          onDirtyChange={(dirty) => {
            setEditing((e) => (dirty ? (e ?? { id: active.id, newest: latest!.id }) : null));
            onUnsaved(dirty);
          }}
          onSaved={() => {
            void queryClient.invalidateQueries({ queryKey: ["model-versions", modelId] });
            setSelectedVersion(null); // jump to the newest version
          }}
        />
      )}
      {active && tab === "project" && (
        <ProjectTab
          projectId={projectId}
          modelId={modelId}
          onGenerated={() => {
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
  useUnsavedGuard(dirty);

  // Monaco's own handles. Kept in refs because markers are pushed onto the
  // model imperatively; `editorReady` is the state that actually re-runs the
  // effect, since mutating a ref never would.
  const editorRef = useRef<Parameters<OnMount>[0] | null>(null);
  const monacoRef = useRef<Parameters<OnMount>[1] | null>(null);
  const [editorReady, setEditorReady] = useState(false);

  // Recomputed as the buffer changes, so a shape error appears while typing
  // rather than only after a rejected save. `saveError` folds the server's own
  // whole-file complaints in; they have no position and land on line 1.
  const diagnostics = useMemo(
    () => modelCodeDiagnostics(source, { saveError: error }),
    [source, error],
  );

  // The layer declared on the cursor's own line, if any — what the inline
  // "Explain" action acts on. Cheap enough to recompute per keystroke: it is
  // the same single-pass extraction the diagnostics already run.
  const cursorLayerType = useMemo(
    () => layerTypeAtLine(source, cursorLine),
    [source, cursorLine],
  );
  const [explainingLayer, setExplainingLayer] = useState<string | null>(null);
  // The selected line range, for the AI edit panel. Null when the selection is
  // empty (a bare caret), since "edit these lines" needs lines.
  const [selection, setSelection] = useState<{ startLine: number; endLine: number } | null>(
    null,
  );

  useEffect(() => {
    const editor = editorRef.current;
    const monaco = monacoRef.current;
    if (!editor || !monaco) return;
    const model = editor.getModel();
    if (!model) return;
    const severities = {
      error: monaco.MarkerSeverity.Error,
      warning: monaco.MarkerSeverity.Warning,
      info: monaco.MarkerSeverity.Info,
    };
    // One owner string: Monaco replaces this owner's markers wholesale on each
    // call, so stale squiggles can't accumulate as the user edits.
    monaco.editor.setModelMarkers(
      model,
      "studio-ir",
      diagnostics.map((d) => ({ ...d, severity: severities[d.severity] })),
    );
  }, [diagnostics, editorReady]);

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center justify-between border-b border-white/8 px-4 py-2 flex-wrap gap-2">
        <span className="font-mono text-xs text-fg-secondary">model.py</span>
        <div className="flex items-center gap-3 flex-wrap">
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
        onMount={(editor, monaco) => {
          editorRef.current = editor;
          monacoRef.current = monaco;
          setEditorReady(true);
          setCursorLine(editor.getPosition()?.lineNumber ?? 1);
          editor.onDidChangeCursorPosition((e) => setCursorLine(e.position.lineNumber));
          editor.onDidChangeCursorSelection((e) => {
            const { startLineNumber, endLineNumber, startColumn, endColumn } = e.selection;
            const empty = startLineNumber === endLineNumber && startColumn === endColumn;
            setSelection(
              empty ? null : { startLine: startLineNumber, endLine: endLineNumber },
            );
          });
        }}
        options={{
          minimap: { enabled: false },
          fontSize: 13,
          scrollBeyondLastLine: false,
          fontFamily: "var(--font-jetbrains), monospace",
        }}
      />

      {explainingLayer !== null && (
        <div className="border-t border-white/8 px-4 py-2">
          <LayerExplainer layerType={explainingLayer} />
        </div>
      )}

      <ProblemsList
        diagnostics={diagnostics}
        onGoToLine={(line) => {
          const editor = editorRef.current;
          if (!editor) return;
          editor.revealLineInCenter(line);
          editor.setPosition({ lineNumber: line, column: 1 });
          editor.focus();
        }}
      />

      <AiCodeEdit
        modelId={modelId}
        path="model.py"
        source={source}
        selection={selection}
        onApply={setBuffer}
      />

      <div className="flex flex-wrap items-center gap-2 border-t border-white/8 px-4 py-2">
        <button
          className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5"
          onClick={() => setOpenLine(cursorLine)}
        >
          Comment on line {cursorLine}
        </button>
        {/* An inline AI action over the cursor's layer (R4.9). A plain button
            rather than a Monaco code action: the lightbulb affordance is
            mouse-first and awkward to reach by keyboard, while this sits in the
            same bar as "Comment on line N" — the idiom this editor already
            uses — and is tabbable for free. Only shown when the cursor is
            actually on a layer, so it never offers an explanation of nothing. */}
        {cursorLayerType !== null && (
          <button
            className="rounded px-2 py-0.5 text-xs text-accent hover:bg-white/5"
            onClick={() =>
              setExplainingLayer((current) =>
                current === cursorLayerType ? null : cursorLayerType,
              )
            }
            aria-expanded={explainingLayer === cursorLayerType}
          >
            {explainingLayer === cursorLayerType ? "Hide" : "Explain"} {cursorLayerType}
          </button>
        )}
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
        <div className="border-t border-white/8 px-4 py-2 overflow-x-auto break-words">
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
  onDirtyChange,
}: {
  modelId: string;
  name: string;
  ir: ModelIr | null;
  onSaved: () => void;
  onDirtyChange: (dirty: boolean) => void;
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
      <ModelBuilder
        modelId={modelId}
        initialIr={initial}
        onSaved={onSaved}
        onDirtyChange={onDirtyChange}
      />
    </div>
  );
}

type SandboxFailure = { lint_output?: unknown; test_output?: unknown };

function ProjectTab({
  projectId,
  modelId,
  onGenerated,
}: {
  projectId: string;
  modelId: string;
  onGenerated: () => void;
}) {
  const [datasetVersionId, setDatasetVersionId] = useState("");
  const [instruction, setInstruction] = useState(
    "Generate a complete training project around this model.",
  );
  const [result, setResult] = useState<{ summary: string; files: string[]; versionId: string } | null>(
    null,
  );
  const [sandboxFailure, setSandboxFailure] = useState<SandboxFailure | null>(null);
  const [announce, setAnnounce] = useState("");
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const datasets = useQuery({
    queryKey: ["datasets", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/datasets", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  // One flat picker across every dataset's ready versions, labeled by name.
  const versionOptions = useQuery({
    queryKey: ["dataset-version-options", projectId, datasets.data?.map((d) => d.id).join(",")],
    enabled: !!datasets.data,
    queryFn: async () => {
      const lists = await Promise.all(
        (datasets.data ?? []).map(async (d) => {
          const { data, error } = await api.GET("/api/v1/datasets/{dataset_id}/versions", {
            params: { path: { dataset_id: d.id } },
          });
          if (error) throw error;
          return (data ?? [])
            .filter((v) => v.status === "ready")
            .map((v) => ({ id: v.id, label: `${d.name} v${v.version}` }));
        }),
      );
      return lists.flat();
    },
  });

  const generate = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/models/{model_id}/generate-project", {
        params: { path: { model_id: modelId } },
        body: { dataset_version_id: datasetVersionId, instruction },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      setSandboxFailure(null);
      setResult({ summary: data.summary, files: data.files, versionId: data.version.id });
      setAnnounce(`Generated v${data.version.version} with ${data.files.length} files.`);
      onGenerated();
    },
    onError: (err) => {
      setResult(null);
      const details = errorDetails(err) as SandboxFailure | null;
      setSandboxFailure(details?.lint_output || details?.test_output ? details : null);
      setAnnounce("");
    },
  });

  async function downloadZip() {
    if (!result) return;
    setDownloading(true);
    setDownloadError(null);
    try {
      const { data, error } = await api.GET("/api/v1/model-versions/{version_id}/files", {
        params: { path: { version_id: result.versionId } },
      });
      if (error) throw error;
      const entries: Record<string, Uint8Array> = {};
      for (const [path, content] of Object.entries(data.files)) {
        entries[path] = new TextEncoder().encode(content);
      }
      const blob = new Blob([zipSync(entries, { level: 6 })], { type: "application/zip" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "project.zip";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(err instanceof Error ? err.message : errorMessage(err));
    } finally {
      setDownloading(false);
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <LiveRegion message={announce} />
      <Card className="flex flex-col gap-3 p-4">
        <p className="text-sm text-fg-secondary">
          Generate a complete, downloadable training project around this model: dataset loading,
          a standalone train/evaluate script, config, a deployment template (Dockerfile +
          requirements.txt), and a test — conditioned on a real dataset version and this
          platform&apos;s detected hardware.
        </p>
        <label className="flex flex-col gap-1 text-xs text-fg-muted">
          Dataset version
          <select
            value={datasetVersionId}
            onChange={(e) => setDatasetVersionId(e.target.value)}
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
          >
            <option value="">Select a ready dataset version…</option>
            {versionOptions.data?.map((v) => (
              <option key={v.id} value={v.id}>
                {v.label}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-fg-muted">
          Instructions
          <textarea
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            rows={3}
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
          />
        </label>
        <div className="flex items-center gap-3 flex-wrap">
          <Button
            onClick={() => generate.mutate()}
            disabled={!datasetVersionId || generate.isPending}
          >
            {generate.isPending ? "Generating…" : "Generate project"}
          </Button>
          <ErrorText>{generate.isError ? errorMessage(generate.error) : null}</ErrorText>
        </div>
      </Card>

      {sandboxFailure && (
        <Card className="flex flex-col gap-2 border-danger/40 bg-danger/5 p-3 text-xs">
          <p className="text-danger">
            The generated project failed its lint/test sandbox gate — nothing was saved. Try
            again, or adjust the instructions.
          </p>
          {typeof sandboxFailure.lint_output === "string" && sandboxFailure.lint_output && (
            <pre className="overflow-x-auto whitespace-pre-wrap text-fg-secondary">
              {sandboxFailure.lint_output}
            </pre>
          )}
          {typeof sandboxFailure.test_output === "string" && sandboxFailure.test_output && (
            <pre className="overflow-x-auto whitespace-pre-wrap text-fg-secondary">
              {sandboxFailure.test_output}
            </pre>
          )}
        </Card>
      )}

      {result && (
        <Card className="flex flex-col gap-2 p-3">
          <p className="text-sm text-fg">{result.summary}</p>
          <ul className="flex flex-wrap gap-2 text-xs text-fg-secondary">
            {result.files.map((f) => (
              <li key={f} className="rounded border border-white/10 px-2 py-0.5 font-mono">
                {f}
              </li>
            ))}
          </ul>
          <div className="flex items-center gap-3">
            <Button onClick={downloadZip} disabled={downloading}>
              {downloading ? "Zipping…" : "Download .zip"}
            </Button>
            <ErrorText>{downloadError}</ErrorText>
          </div>
        </Card>
      )}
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
      <div className="flex gap-6 text-sm text-fg-secondary flex-wrap gap-x-6 gap-y-1">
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
                  className={`flex w-full items-center justify-between px-4 py-2.5 flex-wrap gap-2 transition-colors hover:border-accent/40 ${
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


const PROBLEM_TONE: Record<CodeDiagnostic["severity"], string> = {
  error: "text-danger",
  warning: "text-warning",
  info: "text-fg-secondary",
};

/** The editor's problems, as text.
 *
 *  Not decoration: a Monaco squiggle is painted into the editor's own surface
 *  and is not reachable by a screen reader or by keyboard, so without this list
 *  the diagnostics would exist only for sighted mouse users (NFR-5). Each row
 *  names its line and moves the caret there, which is also the quickest way to
 *  act on one. Severity is carried by a word, not only by colour. */
function ProblemsList({
  diagnostics,
  onGoToLine,
}: {
  diagnostics: CodeDiagnostic[];
  onGoToLine: (line: number) => void;
}) {
  if (diagnostics.length === 0) return null;
  // Errors first: the ones that will actually fail a save.
  const order = { error: 0, warning: 1, info: 2 };
  const sorted = [...diagnostics].sort(
    (a, b) => order[a.severity] - order[b.severity] || a.startLineNumber - b.startLineNumber,
  );
  return (
    <div className="border-t border-white/8 px-4 py-2">
      <h4 className="mb-1 text-xs font-medium text-fg-secondary">
        {diagnostics.length} problem{diagnostics.length === 1 ? "" : "s"}
      </h4>
      <ul className="flex flex-col gap-1">
        {sorted.map((d, i) => (
          <li key={`${d.severity}-${d.startLineNumber}-${i}`} className="text-xs">
            <button
              className="flex w-full items-start gap-2 rounded px-1 py-0.5 text-left hover:bg-white/5"
              onClick={() => onGoToLine(d.startLineNumber)}
            >
              <span className={`font-medium ${PROBLEM_TONE[d.severity]}`}>{d.severity}</span>
              <span className="font-mono text-fg-muted">L{d.startLineNumber}</span>
              <span className="text-fg-secondary min-w-0 break-words">{d.message}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
