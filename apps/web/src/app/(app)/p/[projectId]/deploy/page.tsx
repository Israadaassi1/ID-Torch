"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { CommentsThread } from "@/components/comments";
import { DriftPanel } from "@/components/drift-panel";
import { ExplainPanel } from "@/components/explain-panel";
import { LiveRegion } from "@/components/live-region";
import { RedeployMenu } from "@/components/redeploy-menu";
import { StageMenu } from "@/components/stage-menu";
import { Badge, Button, Card, ErrorText, Input, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { API_URL } from "@/lib/auth-store";
import type { Stage } from "@/lib/registry";
import { studioSocket } from "@/lib/ws";

const STAGE_TONE: Record<string, Tone> = {
  none: "default",
  staging: "warning",
  production: "success",
  archived: "default",
};

const DEPLOY_TONE: Record<string, Tone> = {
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
  const [announce, setAnnounce] = useState("");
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
    onSuccess: (_data, id) => {
      const title = alerts.data?.find((a) => a.id === id)?.title;
      setAnnounce(title ? `Dismissed: ${title}.` : "Alert dismissed.");
      void queryClient.invalidateQueries({ queryKey: ["alerts", projectId] });
    },
  });

  if (!alerts.data?.length) return null;

  return (
    <section>
      <h2 className="mb-3 text-sm font-medium text-warning">Alerts</h2>
      <LiveRegion message={announce} />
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
  const [announce, setAnnounce] = useState("");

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
    onSuccess: (_data, name) => {
      setCreating(false);
      setError(null);
      setAnnounce(`Created registry model ${name}.`);
      void queryClient.invalidateQueries({ queryKey: ["registry", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <section>
      <LiveRegion message={announce} />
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
  const [announce, setAnnounce] = useState("");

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
    onSuccess: (_data, runId) => {
      const runName = runs.data?.find((r) => r.id === runId)?.name;
      setAnnounce(`Registered ${runName ?? "the run"} as a new version of ${model.name}.`);
      void queryClient.invalidateQueries({ queryKey: ["registry-versions", model.id] });
    },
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
    onSuccess: (_data, { versionId, stage }) => {
      const v = versions.data?.find((x) => x.id === versionId)?.version;
      setAnnounce(`${model.name} v${v ?? "?"} moved to ${stage}.`);
      void queryClient.invalidateQueries({ queryKey: ["registry-versions", model.id] });
    },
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
    onSuccess: (_data, versionId) => {
      const v = versions.data?.find((x) => x.id === versionId)?.version;
      setAnnounce(`Deployed ${model.name} v${v ?? "?"} as a new endpoint.`);
      void queryClient.invalidateQueries({ queryKey: ["deployments", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const requestPromotion = useMutation({
    mutationFn: async (versionId: string) => {
      const { error } = await api.POST(
        "/api/v1/registry-versions/{version_id}/request-promotion",
        { params: { path: { version_id: versionId } } },
      );
      if (error) throw error;
    },
    onSuccess: (_data, versionId) => {
      const v = versions.data?.find((x) => x.id === versionId)?.version;
      setAnnounce(`Requested production promotion for ${model.name} v${v ?? "?"}.`);
      void queryClient.invalidateQueries({ queryKey: ["registry-versions", model.id] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const rejectPromotion = useMutation({
    mutationFn: async (versionId: string) => {
      const { error } = await api.POST(
        "/api/v1/registry-versions/{version_id}/reject-promotion",
        { params: { path: { version_id: versionId } } },
      );
      if (error) throw error;
    },
    onSuccess: (_data, versionId) => {
      const v = versions.data?.find((x) => x.id === versionId)?.version;
      setAnnounce(`Rejected the promotion request for ${model.name} v${v ?? "?"}.`);
      void queryClient.invalidateQueries({ queryKey: ["registry-versions", model.id] });
    },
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
      <LiveRegion message={announce} />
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
            siblings={versions.data ?? []}
            stagePending={setStage.isPending}
            onStage={(stage) => setStage.mutate({ versionId: v.id, stage })}
            onDeploy={() => deploy.mutate(v.id)}
            onRequestPromotion={() => requestPromotion.mutate(v.id)}
            onRejectPromotion={() => rejectPromotion.mutate(v.id)}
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
  run_id: string | null;
  metrics: { value?: number } | null;
  promotion_requested_by: string | null;
};

function VersionRow({
  projectId,
  version,
  siblings,
  stagePending,
  onStage,
  onDeploy,
  onRequestPromotion,
  onRejectPromotion,
}: {
  projectId: string;
  version: Version;
  siblings: Version[];
  stagePending: boolean;
  onStage: (stage: Stage) => void;
  onDeploy: () => void;
  onRequestPromotion: () => void;
  onRejectPromotion: () => void;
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
          {version.promotion_requested_by && (
            <span title="Waiting for an admin to approve or reject">
              <Badge tone="warning">promotion requested</Badge>
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          {version.promotion_requested_by ? (
            <button
              className="rounded px-2 py-0.5 text-xs text-danger hover:bg-white/5"
              onClick={onRejectPromotion}
            >
              Reject
            </button>
          ) : (
            version.stage !== "production" && (
              <button
                className="rounded px-2 py-0.5 text-xs text-fg-secondary hover:bg-white/5"
                title="Ask an admin to promote this version to production"
                onClick={onRequestPromotion}
              >
                Request promotion
              </button>
            )
          )}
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
          <StageMenu
            version={version}
            siblings={siblings}
            disabled={stagePending}
            onStage={onStage}
          />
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
      {explainOpen && <ExplainPanel versionId={version.id} runId={version.run_id} />}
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
    registry_version_id: string;
    active_build_id: string | null;
    previous_build_id: string | null;
    rate_limit_per_minute: number | null;
  };
}) {
  const queryClient = useQueryClient();
  const [key, setKey] = useState<string | null>(null);
  const [tryOut, setTryOut] = useState(false);
  const [driftOpen, setDriftOpen] = useState(false);
  const [announce, setAnnounce] = useState("");

  const rollback = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/deployments/{deployment_id}/rollback", {
        params: { path: { deployment_id: deployment.id } },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setAnnounce(`${deployment.slug} rolled back to its previous version.`);
      void queryClient.invalidateQueries({ queryKey: ["deployments"] });
    },
  });

  const stop = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/deployments/{deployment_id}/stop", {
        params: { path: { deployment_id: deployment.id } },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      setAnnounce(`${deployment.slug} stopped.`);
      void queryClient.invalidateQueries({ queryKey: ["deployments"] });
    },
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
    onSuccess: (data) => {
      setKey(data.key);
      setAnnounce(`New endpoint key created for ${deployment.slug}. Copy it now — it won't be shown again.`);
      void queryClient.invalidateQueries({ queryKey: ["endpoint-keys", deployment.id] });
    },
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

  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
      <Card className="p-4">
        <LiveRegion message={announce} />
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
          <RedeployMenu
            deploymentId={deployment.id}
            currentVersionId={deployment.registry_version_id}
          />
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
                className={`rounded px-2 py-0.5 text-xs hover:bg-white/5 ${
                  driftOpen ? "text-accent" : "text-fg-secondary"
                }`}
                onClick={() => setDriftOpen((v) => !v)}
              >
                Drift
              </button>
            </>
          )}
        </div>
        <FailedBuildBanner deploymentId={deployment.id} activeBuildId={deployment.active_build_id} />
        {metrics.data && <MetricsRow metrics={metrics.data as Record<string, number>} />}
        {key && (
          <p className="mt-2 break-all rounded bg-elevated px-2 py-1 font-mono text-[11px] text-warning">
            {key}
            <span className="block text-fg-muted">Copy now — shown once.</span>
          </p>
        )}
        <RateLimitControl
          deploymentId={deployment.id}
          slug={deployment.slug}
          current={deployment.rate_limit_per_minute}
          onAnnounce={setAnnounce}
        />
        <KeysList deploymentId={deployment.id} onAnnounce={setAnnounce} />
        {tryOut && <TryEndpoint slug={deployment.slug} apiKey={key} />}
        {driftOpen && <DriftPanel deploymentId={deployment.id} />}
      </Card>
    </motion.div>
  );
}

function RateLimitControl({
  deploymentId,
  slug,
  current,
  onAnnounce,
}: {
  deploymentId: string;
  slug: string;
  current: number | null;
  onAnnounce: (message: string) => void;
}) {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState(current?.toString() ?? "");

  const setLimit = useMutation({
    mutationFn: async (value: number | null) => {
      const { error } = await api.PATCH("/api/v1/deployments/{deployment_id}/rate-limit", {
        params: { path: { deployment_id: deploymentId } },
        body: { rate_limit_per_minute: value },
      });
      if (error) throw error;
    },
    onSuccess: (_data, value) => {
      onAnnounce(
        value == null
          ? `Removed ${slug}'s rate limit.`
          : `${slug} capped at ${value} requests/minute.`,
      );
      void queryClient.invalidateQueries({ queryKey: ["deployments"] });
    },
  });

  return (
    <div className="mt-2 flex items-center gap-2 text-xs text-fg-secondary">
      <span>Rate limit</span>
      <input
        type="number"
        min={1}
        max={100_000}
        placeholder="unlimited"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        className="w-24 rounded border border-white/10 bg-elevated px-2 py-0.5 text-xs text-fg"
      />
      <span className="text-fg-muted">req/min</span>
      <button
        className="rounded px-2 py-0.5 text-primary hover:bg-white/5 disabled:opacity-40"
        disabled={setLimit.isPending}
        onClick={() => setLimit.mutate(draft.trim() === "" ? null : Number(draft))}
      >
        Set
      </button>
      {current != null && (
        <button
          className="rounded px-2 py-0.5 text-fg-secondary hover:bg-white/5"
          disabled={setLimit.isPending}
          onClick={() => {
            setDraft("");
            setLimit.mutate(null);
          }}
        >
          Clear
        </button>
      )}
    </div>
  );
}

function FailedBuildBanner({
  deploymentId,
  activeBuildId,
}: {
  deploymentId: string;
  activeBuildId: string | null;
}) {
  const builds = useQuery({
    queryKey: ["deployment-builds", deploymentId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/deployments/{deployment_id}/builds", {
        params: { path: { deployment_id: deploymentId } },
      });
      if (error) throw error;
      return data;
    },
  });

  // Builds come back newest-first — the most recent one failing (and not
  // being what's actually serving) means a redeploy silently fell back to
  // the previous build (R3.2) rather than succeeding.
  const latest = builds.data?.[0];
  if (!latest || latest.status !== "failed" || latest.id === activeBuildId) return null;

  return (
    <p className="mt-2 rounded bg-danger/10 px-2 py-1 text-xs text-danger">
      Last redeploy failed — still serving the previous version. {latest.error}
    </p>
  );
}

function KeysList({
  deploymentId,
  onAnnounce,
}: {
  deploymentId: string;
  onAnnounce: (message: string) => void;
}) {
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);

  const keys = useQuery({
    queryKey: ["endpoint-keys", deploymentId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/deployments/{deployment_id}/keys", {
        params: { path: { deployment_id: deploymentId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const revoke = useMutation({
    mutationFn: async (keyId: string) => {
      const { error } = await api.POST(
        "/api/v1/deployments/{deployment_id}/keys/{key_id}/revoke",
        { params: { path: { deployment_id: deploymentId, key_id: keyId } } },
      );
      if (error) throw error;
    },
    onSuccess: (_data, keyId) => {
      setError(null);
      const name = keys.data?.find((k) => k.id === keyId)?.name;
      onAnnounce(`Revoked endpoint key${name ? ` "${name}"` : ""}.`);
      void queryClient.invalidateQueries({ queryKey: ["endpoint-keys", deploymentId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  if (!keys.data?.length) return null;
  return (
    <div className="mt-2 flex flex-col gap-1">
      <ErrorText>{error}</ErrorText>
      {keys.data.map((k) => (
        <div
          key={k.id}
          className="flex items-center justify-between rounded bg-elevated px-2 py-1 text-[11px]"
        >
          <span className="text-fg-secondary">
            {k.name}
            {k.revoked_at && <span className="ml-2 text-fg-muted">revoked</span>}
          </span>
          {!k.revoked_at && (
            <button
              className="text-danger hover:underline disabled:opacity-40"
              disabled={revoke.isPending}
              onClick={() => revoke.mutate(k.id)}
            >
              Revoke
            </button>
          )}
        </div>
      ))}
    </div>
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
