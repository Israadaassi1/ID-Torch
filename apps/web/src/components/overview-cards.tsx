"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

import { Badge, Button, Card, type Tone } from "@/components/ui";
import { useAgentInbox } from "@/lib/agent-inbox";
import { api } from "@/lib/api/client";
import { sectionHref } from "@/lib/nav";
import { deployTone, latest, nextStep } from "@/lib/overview";

const RUN_TONE: Record<string, Tone> = {
  queued: "default",
  starting: "warning",
  running: "primary",
  succeeded: "success",
  failed: "danger",
  stopped: "warning",
  paused: "warning",
};

/** Live project summary (docs/07-ui-ux-spec.md §4.1): what exists, what is
 * running, and the one next step, with every empty state offering an AI action. */
export function OverviewCards({ projectId }: { projectId: string }) {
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
  const runs = useQuery({
    queryKey: ["runs", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/runs", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });
  const registry = useQuery({
    queryKey: ["registry", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/registry", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });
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

  const loaded = [datasets, models, runs, registry, deployments].every((q) => q.data);
  const step = loaded
    ? nextStep({
        datasets: datasets.data!.length,
        models: models.data!.length,
        runs: runs.data!.length,
        succeededRuns: runs.data!.filter((r) => r.status === "succeeded").length,
        registry: registry.data!.length,
        deployments: deployments.data!.length,
      })
    : null;

  const ask = (prompt: string) => useAgentInbox.getState().ask(prompt);

  return (
    <div className="@container mb-6 flex flex-col gap-4">
      {step && (
        <Card className="flex flex-wrap items-center justify-between gap-3 border-primary/30 bg-primary/5 p-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wide text-primary">Next step</p>
            <p className="text-sm font-medium text-fg">{step.title}</p>
            <p className="text-sm text-fg-secondary">{step.detail}</p>
          </div>
          <div className="flex gap-2">
            <Link
              href={sectionHref(projectId, step.segment)}
              className="rounded-lg border border-white/10 px-4 py-2 text-sm text-fg-secondary transition-colors hover:bg-white/5 hover:text-fg"
            >
              Open
            </Link>
            <Button onClick={() => ask(step.prompt)}>✦ Ask the AI</Button>
          </div>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 @lg:grid-cols-2">
        <SummaryCard
          title="Datasets"
          count={datasets.data?.length}
          href={sectionHref(projectId, "data")}
          emptyText="No datasets yet."
          emptyPrompt="Help me upload and analyze my first dataset."
          onAsk={ask}
          rows={latest(datasets.data).map((d) => ({
            key: d.id,
            label: d.name,
            badge: d.modality ? <Badge>{d.modality}</Badge> : null,
          }))}
        />
        <SummaryCard
          title="Models"
          count={models.data?.length}
          href={sectionHref(projectId, "models")}
          emptyText="No models yet."
          emptyPrompt="Build me a model. Ask what you need to know about my data first."
          onAsk={ask}
          rows={latest(models.data).map((m) => ({
            key: m.id,
            label: m.name,
            badge: <Badge>{m.task.replaceAll("_", " ")}</Badge>,
          }))}
        />
        <SummaryCard
          title="Recent runs"
          count={runs.data?.length}
          href={sectionHref(projectId, "train")}
          emptyText="No runs yet."
          emptyPrompt="Train my model and show me how it goes."
          onAsk={ask}
          rows={latest(runs.data).map((r) => ({
            key: r.id,
            label: r.name,
            badge: <Badge tone={RUN_TONE[r.status] ?? "default"}>{r.status}</Badge>,
            detail:
              r.best_metric && typeof r.best_metric.value === "number"
                ? `best ${String(r.best_metric.name ?? "metric")} ${r.best_metric.value.toFixed(3)}`
                : undefined,
          }))}
        />
        <SummaryCard
          title="Endpoints"
          count={deployments.data?.length}
          href={sectionHref(projectId, "deploy")}
          emptyText={
            registry.data?.length
              ? "No endpoints yet."
              : "Nothing registered or deployed yet."
          }
          emptyPrompt="Register my best run and deploy it as an endpoint."
          onAsk={ask}
          rows={latest(deployments.data).map((d) => ({
            key: d.id,
            label: d.slug,
            badge: <Badge tone={deployTone(d.status)}>{d.status}</Badge>,
          }))}
          footer={
            registry.data?.length
              ? `${registry.data.length} registered model${registry.data.length === 1 ? "" : "s"}`
              : undefined
          }
        />
      </div>
    </div>
  );
}

function SummaryCard({
  title,
  count,
  href,
  rows,
  emptyText,
  emptyPrompt,
  onAsk,
  footer,
}: {
  title: string;
  count: number | undefined;
  href: string;
  rows: { key: string; label: string; badge: React.ReactNode; detail?: string }[];
  emptyText: string;
  emptyPrompt: string;
  onAsk: (prompt: string) => void;
  footer?: string;
}) {
  return (
    <Card className="flex flex-col gap-3 p-4">
      <div className="flex items-baseline justify-between">
        <h3 className="text-sm font-medium text-fg-secondary">{title}</h3>
        <Link href={href} className="text-xs text-accent hover:underline">
          View →
        </Link>
      </div>
      {count === undefined ? (
        <p className="text-sm text-fg-muted">Loading…</p>
      ) : count === 0 ? (
        <div className="flex flex-col items-start gap-2">
          <p className="text-sm text-fg-muted">{emptyText}</p>
          <button
            onClick={() => onAsk(emptyPrompt)}
            className="text-sm text-primary hover:underline"
          >
            ✦ Ask the AI to help
          </button>
        </div>
      ) : (
        <>
          <p className="text-2xl font-semibold text-fg">{count}</p>
          <ul className="flex flex-col gap-1.5">
            {rows.map((row) => (
              <li key={row.key} className="flex items-center justify-between gap-2 text-sm">
                <span className="min-w-0 truncate text-fg-secondary">
                  {row.label}
                  {row.detail && (
                    <span className="block truncate text-xs text-fg-muted">{row.detail}</span>
                  )}
                </span>
                <span className="shrink-0">{row.badge}</span>
              </li>
            ))}
          </ul>
        </>
      )}
      {footer && <p className="text-xs text-fg-muted">{footer}</p>}
    </Card>
  );
}
