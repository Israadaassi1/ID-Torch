"use client";

import Editor from "@monaco-editor/react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { studioSocket } from "@/lib/ws";

type ShapeReport = {
  input_shape: number[];
  nodes: { id: string; type: string; output_shape: number[]; param_count: number }[];
  output_shape: number[];
  total_params: number;
};

export default function ModelsPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  const [selectedModel, setSelectedModel] = useState<string | null>(null);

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
      <main className="min-w-0 flex-1">
        {active ? (
          <ModelDetail key={active.id} modelId={active.id} name={active.name} task={active.task} />
        ) : (
          <Card className="p-10 text-center text-sm text-fg-secondary">
            Create a model from a template to get started.
          </Card>
        )}
      </main>
    </div>
  );
}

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
  const [template, setTemplate] = useState("image_classification_cnn");
  const [error, setError] = useState<string | null>(null);

  const create = useMutation({
    mutationFn: async (name: string) => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/models", {
        params: { path: { project_id: projectId } },
        body: {
          name,
          task:
            template === "tabular_mlp"
              ? "tabular_classification"
              : "image_classification",
          template,
          template_params: null,
        },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      setCreating(false);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["models", projectId] });
      onSelect(data.ml_model_id);
    },
    onError: (err) => setError(errorMessage(err)),
  });

  return (
    <div className="flex flex-col gap-3">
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
            create.mutate(String(new FormData(e.currentTarget).get("name")));
          }}
        >
          <Input name="name" placeholder="Model name" required autoFocus />
          <select
            value={template}
            onChange={(e) => setTemplate(e.target.value)}
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
          >
            <option value="image_classification_cnn">Image classifier (CNN)</option>
            <option value="tabular_mlp">Tabular MLP</option>
          </select>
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
  modelId,
  name,
  task,
}: {
  modelId: string;
  name: string;
  task: string;
}) {
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<"code" | "structure">("code");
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
          {(["code", "structure"] as const).map((t) => (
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
    </div>
  );
}

function CodeTab({
  modelId,
  versionId,
  onSaved,
}: {
  modelId: string;
  versionId: string;
  onSaved: () => void;
}) {
  const [buffer, setBuffer] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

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
        options={{
          minimap: { enabled: false },
          fontSize: 13,
          scrollBeyondLastLine: false,
          fontFamily: "var(--font-jetbrains), monospace",
        }}
      />
    </Card>
  );
}

function StructureTab({ report }: { report: ShapeReport | null }) {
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
      <div className="flex flex-col items-stretch gap-0">
        {report.nodes.map((node, i) => (
          <div key={node.id} className="flex flex-col items-center">
            {i > 0 && <div className="h-4 w-px bg-white/15" />}
            <Card className="flex w-full max-w-lg items-center justify-between px-4 py-2.5">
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
          </div>
        ))}
      </div>
    </div>
  );
}
