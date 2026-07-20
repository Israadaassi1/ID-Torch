"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { CommentsThread } from "@/components/comments";
import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { API_URL } from "@/lib/auth-store";
import { studioSocket } from "@/lib/ws";

const STAGE_TONE: Record<string, "default" | "primary" | "success" | "warning"> = {
  none: "default",
  staging: "warning",
  production: "success",
  archived: "default",
};

const DEPLOY_TONE: Record<string, "default" | "primary" | "success" | "warning" | "danger"> = {
  building: "warning",
  deploying: "warning",
  healthy: "success",
  degraded: "warning",
  stopped: "default",
  failed: "danger",
};

export default function DeployPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();

  useEffect(() => {
    return studioSocket.subscribe(`project:${projectId}`, (envelope) => {
      if (
        envelope.event.startsWith("registry.") ||
        envelope.event.startsWith("deployment.")
      ) {
        void queryClient.invalidateQueries({ queryKey: ["registry", projectId] });
        void queryClient.invalidateQueries({ queryKey: ["deployments", projectId] });
        void queryClient.invalidateQueries({ queryKey: ["registry-versions"] });
        void queryClient.invalidateQueries({ queryKey: ["alerts", projectId] });
      }
    });
  }, [projectId, queryClient]);

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-8">
      <div>
        <h1 className="mb-1 text-xl font-semibold text-fg">Registry & Deployments</h1>
        <p className="text-sm text-fg-secondary">
          Register trained models, promote versions, and serve them behind an API.
        </p>
      </div>
      <AlertsSection projectId={projectId} />
      <RegistrySection projectId={projectId} />
      <DeploymentsSection projectId={projectId} />
    </div>
  );
}

function AlertsSection({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const alerts = useQuery({
    queryKey: ["alerts", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/alerts", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const ack = useMutation({
    mutationFn: async (id: string) => {
      const { error } = await api.POST("/api/v1/alerts/{alert_id}/ack", {
        params: { path: { alert_id: id } },
      });
      if (error) throw error;
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["alerts", projectId] }),
  });

  if (!alerts.data?.length) return null;

  return (
    <section>
      <h2 className="mb-3 text-sm font-medium text-warning">Alerts</h2>
      <div className="flex flex-col gap-2">
        {alerts.data.map((a) => (
          <Card key={a.id} className="border-warning/30 p-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-sm font-medium text-fg">{a.title}</p>
                <p className="text-xs text-fg-secondary">{a.body_md}</p>
                {a.ai_recommendation_md && (
                  <p className="mt-1 text-xs text-accent">💡 {a.ai_recommendation_md}</p>
                )}
              </div>
              <button
                className="shrink-0 rounded px-2 py-0.5 text-xs text-fg-secondary hover:bg-white/5"
                onClick={() => ack.mutate(a.id)}
              >
                Dismiss
              </button>
            </div>
          </Card>
        ))}
      </div>
    </section>
  );
}

function RegistrySection({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const models = useQuery({
    queryKey: ["registry", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/registry", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const create = useMutation({
    mutationFn: async (name: string) => {
      const { error } = await api.POST("/api/v1/projects/{project_id}/registry", {
        params: { path: { project_id: projectId } },
        body: { name },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setCreating(false);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["registry", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <section>
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-medium text-fg-secondary">Model Registry</h2>
        <Button variant="ghost" onClick={() => setCreating((v) => !v)}>
          {creating ? "Cancel" : "New model"}
        </Button>
      </div>
      {creating && (
        <Card className="mb-3 p-4">
          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              create.mutate(String(new FormData(e.currentTarget).get("name")));
            }}
          >
            <Input name="name" placeholder="e.g. iris-classifier" required autoFocus />
            <Button type="submit" disabled={create.isPending}>
              Create
            </Button>
          </form>
          <ErrorText>{error}</ErrorText>
        </Card>
      )}
      {models.data?.length === 0 && (
        <Card className="p-6 text-center text-sm text-fg-secondary">
          No registered models yet. Register a succeeded run to version it.
        </Card>
      )}
      <div className="flex flex-col gap-3">
        {models.data?.map((m) => (
          <RegistryModelCard key={m.id} projectId={projectId} model={m} />
        ))}
      </div>
    </section>
  );
}

function RegistryModelCard({
  projectId,
  model,
}: {
  projectId: string;
  model: { id: string; name: string; description: string | null };
}) {
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);

  const versions = useQuery({
    queryKey: ["registry-versions", model.id],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/registry/{model_id}/versions", {
        params: { path: { model_id: model.id } },
      });
      if (error) throw error;
      return data;
    },
  });

  const runs = useQuery({
    queryKey: ["succeeded-runs", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/runs", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data.filter((r) => r.status === "succeeded");
    },
  });

  const register = useMutation({
    mutationFn: async (runId: string) => {
      const { error } = await api.POST("/api/v1/registry/{model_id}/versions", {
        params: { path: { model_id: model.id } },
        body: { run_id: runId },
      });
      if (error) throw error;
    },
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: ["registry-versions", model.id] }),
    onError: (e) => setError(errorMessage(e)),
  });

  const setStage = useMutation({
    mutationFn: async (args: { versionId: string; stage: string }) => {
      const { error } = await api.POST("/api/v1/registry-versions/{version_id}/stage", {
        params: { path: { version_id: args.versionId } },
        body: { stage: args.stage as "none" | "staging" | "production" | "archived" },
      });
      if (error) throw error;
    },
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: ["registry-versions", model.id] }),
    onError: (e) => setError(errorMessage(e)),
  });

  const deploy = useMutation({
    mutationFn: async (versionId: string) => {
      const { error } = await api.POST("/api/v1/projects/{project_id}/deployments", {
        params: { path: { project_id: projectId } },
        body: { registry_version_id: versionId, name: model.name },
      });
      if (error) throw error;
    },
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: ["deployments", projectId] }),
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="font-medium text-fg">{model.name}</h3>
        <select
          className="rounded-md border border-white/10 bg-elevated px-2 py-1 text-xs text-fg-secondary"
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) register.mutate(e.target.value);
            e.target.value = "";
          }}
        >
          <option value="" disabled>
            Register a run…
          </option>
          {runs.data?.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name}
            </option>
          ))}
        </select>
      </div>
      <ErrorText>{error}</ErrorText>
      <ul className="flex flex-col gap-2">
        {versions.data?.length === 0 && (
          <li className="text-xs text-fg-muted">No versions yet.</li>
        )}
        {versions.data?.map((v) => (
          <VersionRow
            key={v.id}
            projectId={projectId}
            version={v}
            onPromote={() => setStage.mutate({ versionId: v.id, stage: "production" })}
            onDeploy={() => deploy.mutate(v.id)}
          />
        ))}
      </ul>
    </Card>
  );
}

type Version = {
  id: string;
  version: number;
  stage: string;
  metrics: { value?: number } | null;
};

function VersionRow({
  projectId,
  version,
  onPromote,
  onDeploy,
}: {
  projectId: string;
  version: Version;
  onPromote: () => void;
  onDeploy: () => void;
}) {
  const [explainOpen, setExplainOpen] = useState(false);
  const [discussOpen, setDiscussOpen] = useState(false);

  return (
    <li className="rounded-lg bg-elevated px-3 py-2">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs text-fg">v{version.version}</span>
          <Badge tone={STAGE_TONE[version.stage] ?? "default"}>{version.stage}</Badge>
          {version.metrics?.value != null && (
            <span className="text-xs text-fg-muted">
              {typeof version.metrics.value === "number"
                ? version.metrics.value.toFixed(3)
                : String(version.metrics.value)}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            className={`rounded px-2 py-0.5 text-xs hover:bg-white/5 ${
              discussOpen ? "text-accent" : "text-fg-secondary"
            }`}
            onClick={() => setDiscussOpen((v) => !v)}
          >
            Discuss
          </button>
          <button
            className={`rounded px-2 py-0.5 text-xs hover:bg-white/5 ${
              explainOpen ? "text-accent" : "text-fg-secondary"
            }`}
            onClick={() => setExplainOpen((v) => !v)}
          >
            Explain
          </button>
          {version.stage !== "production" && (
            <button
              className="rounded px-2 py-0.5 text-xs text-success hover:bg-white/5"
              onClick={onPromote}
            >
              Promote
            </button>
          )}
          <button
            className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5"
            onClick={onDeploy}
          >
            Deploy
          </button>
          <a
            className="rounded px-2 py-0.5 text-xs text-fg-secondary hover:bg-white/5"
            href={`${API_URL}/api/v1/registry-versions/${version.id}/download`}
          >
            ↓
          </a>
        </div>
      </div>
      {explainOpen && <ExplainPanel versionId={version.id} />}
      {discussOpen && (
        <CommentsThread
          projectId={projectId}
          targetType="registry_version"
          targetId={version.id}
        />
      )}
    </li>
  );
}

type Explanation = {
  id: string;
  status: string;
  error: string | null;
  result: {
    baseline_accuracy?: number;
    features?: { feature: string; importance: number }[];
  } | null;
};

function ExplainPanel({ versionId }: { versionId: string }) {
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);

  const explanations = useQuery({
    queryKey: ["explanations", versionId],
    queryFn: async () => {
      const { data, error } = await api.GET(
        "/api/v1/registry-versions/{version_id}/explanations",
        { params: { path: { version_id: versionId } } },
      );
      if (error) throw error;
      return data as Explanation[];
    },
    refetchInterval: (q) =>
      (q.state.data ?? []).some((e) => e.status === "running") ? 2000 : false,
  });

  const explain = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/registry-versions/{version_id}/explain", {
        params: { path: { version_id: versionId } },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["explanations", versionId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const latest = explanations.data?.[0];
  const features = latest?.result?.features ?? [];
  const maxImportance = Math.max(0.0001, ...features.map((f) => f.importance));

  return (
    <div className="mt-2 border-t border-white/8 pt-2">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs text-fg-muted">
          Permutation feature importance
          {latest?.result?.baseline_accuracy != null &&
            ` · baseline acc ${latest.result.baseline_accuracy.toFixed(3)}`}
        </span>
        <button
          className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5 disabled:opacity-40"
          disabled={explain.isPending || latest?.status === "running"}
          onClick={() => explain.mutate()}
        >
          {latest ? "Recompute" : "Compute"}
        </button>
      </div>
      <ErrorText>{error}</ErrorText>
      {latest?.status === "failed" && (
        <p className="text-xs text-danger">{latest.error ?? "Explanation failed."}</p>
      )}
      {latest && latest.status !== "ready" && latest.status !== "failed" && (
        <p className="text-xs text-fg-muted">Computing…</p>
      )}
      {features.length > 0 && (
        <div className="flex flex-col gap-1">
          {features.map((f) => (
            <div key={f.feature} className="flex items-center gap-2">
              <span className="w-24 shrink-0 truncate font-mono text-[11px] text-fg-secondary">
                {f.feature}
              </span>
              <div className="h-3 flex-1 overflow-hidden rounded bg-white/5">
                <div
                  className="h-full rounded bg-accent/70"
                  style={{ width: `${Math.max(2, (f.importance / maxImportance) * 100)}%` }}
                />
              </div>
              <span className="w-12 shrink-0 text-right font-mono text-[11px] text-accent">
                {f.importance.toFixed(3)}
              </span>
            </div>
          ))}
        </div>
      )}
      {!latest && (
        <p className="text-xs text-fg-muted">
          No explanation yet — compute one to rank which features drive predictions.
        </p>
      )}
    </div>
  );
}

function DeploymentsSection({ projectId }: { projectId: string }) {
  const deployments = useQuery({
    queryKey: ["deployments", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/deployments", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  return (
    <section>
      <h2 className="mb-3 text-sm font-medium text-fg-secondary">Endpoints</h2>
      {deployments.data?.length === 0 && (
        <Card className="p-6 text-center text-sm text-fg-secondary">
          No endpoints yet. Deploy a registry version to serve it.
        </Card>
      )}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {deployments.data?.map((d) => (
          <DeploymentCard key={d.id} deployment={d} />
        ))}
      </div>
    </section>
  );
}

function DeploymentCard({
  deployment,
}: {
  deployment: {
    id: string;
    slug: string;
    status: string;
    previous_build_id: string | null;
  };
}) {
  const queryClient = useQueryClient();
  const [key, setKey] = useState<string | null>(null);
  const [tryOut, setTryOut] = useState(false);

  const rollback = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/deployments/{deployment_id}/rollback", {
        params: { path: { deployment_id: deployment.id } },
      });
      if (error) throw error;
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["deployments"] }),
  });

  const stop = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/deployments/{deployment_id}/stop", {
        params: { path: { deployment_id: deployment.id } },
      });
      if (error) throw error;
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["deployments"] }),
  });

  const mintKey = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/deployments/{deployment_id}/keys", {
        params: { path: { deployment_id: deployment.id } },
        body: { name: "console" },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => setKey(data.key),
  });

  const metrics = useQuery({
    queryKey: ["endpoint-metrics", deployment.id],
    enabled: deployment.status === "healthy",
    refetchInterval: 5000,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/deployments/{deployment_id}/metrics", {
        params: { path: { deployment_id: deployment.id } },
      });
      if (error) throw error;
      return data;
    },
  });

  const driftCheck = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST(
        "/api/v1/deployments/{deployment_id}/drift-check",
        { params: { path: { deployment_id: deployment.id } } },
      );
      if (error) throw error;
    },
  });

  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
      <Card className="p-4">
        <div className="mb-2 flex items-center justify-between">
          <span className="font-mono text-xs text-fg">{deployment.slug}</span>
          <Badge tone={DEPLOY_TONE[deployment.status] ?? "default"}>
            {deployment.status}
          </Badge>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            className="rounded px-2 py-0.5 text-xs text-primary hover:bg-white/5 disabled:opacity-40"
            disabled={!deployment.previous_build_id || rollback.isPending}
            onClick={() => rollback.mutate()}
          >
            Rollback
          </button>
          <button
            className="rounded px-2 py-0.5 text-xs text-danger hover:bg-white/5"
            onClick={() => stop.mutate()}
          >
            Stop
          </button>
          <button
            className="rounded px-2 py-0.5 text-xs text-fg-secondary hover:bg-white/5"
            onClick={() => mintKey.mutate()}
          >
            New key
          </button>
          {deployment.status === "healthy" && (
            <>
              <button
                className="rounded px-2 py-0.5 text-xs text-accent hover:bg-white/5"
                onClick={() => setTryOut((v) => !v)}
              >
                Try it
              </button>
              <button
                className="rounded px-2 py-0.5 text-xs text-fg-secondary hover:bg-white/5"
                onClick={() => driftCheck.mutate()}
              >
                Check drift
              </button>
            </>
          )}
        </div>
        {metrics.data && <MetricsRow metrics={metrics.data as Record<string, number>} />}
        {key && (
          <p className="mt-2 break-all rounded bg-elevated px-2 py-1 font-mono text-[11px] text-warning">
            {key}
            <span className="block text-fg-muted">Copy now — shown once.</span>
          </p>
        )}
        {tryOut && <TryEndpoint slug={deployment.slug} apiKey={key} />}
      </Card>
    </motion.div>
  );
}

function MetricsRow({ metrics }: { metrics: Record<string, number> }) {
  if ((metrics.total_predictions ?? 0) === 0) return null;
  return (
    <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-fg-muted">
      <span>{metrics.total_predictions} preds</span>
      <span>p50 {metrics.p50_ms}ms</span>
      <span>p95 {metrics.p95_ms}ms</span>
      {(metrics.errors_window ?? 0) > 0 && (
        <span className="text-danger">{metrics.errors_window} err</span>
      )}
    </div>
  );
}

function TryEndpoint({ slug, apiKey }: { slug: string; apiKey: string | null }) {
  const [input, setInput] = useState("[0.0, 0.0]");
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setError(null);
    setResult(null);
    if (!apiKey) {
      setError("Mint an endpoint key first.");
      return;
    }
    try {
      const res = await fetch(`${API_URL}/api/v1/endpoints/${slug}/predict`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-endpoint-key": apiKey },
        body: JSON.stringify({ inputs: JSON.parse(input) }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body?.error?.message ?? `HTTP ${res.status}`);
      setResult(JSON.stringify(body, null, 1));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed.");
    }
  }

  return (
    <div className="mt-3 flex flex-col gap-2 border-t border-white/8 pt-3">
      <div className="flex gap-2">
        <Input value={input} onChange={(e) => setInput(e.target.value)} />
        <Button onClick={run}>Predict</Button>
      </div>
      <ErrorText>{error}</ErrorText>
      {result && (
        <pre className="overflow-x-auto rounded bg-elevated p-2 font-mono text-[11px] text-fg-secondary">
          {result}
        </pre>
      )}
    </div>
  );
}
