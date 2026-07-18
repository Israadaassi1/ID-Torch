"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams } from "next/navigation";
import { useState } from "react";
import ReactMarkdown from "react-markdown";

import { Badge, Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";

const STATUS_TONE: Record<string, "default" | "primary" | "success" | "warning" | "danger"> = {
  queued: "default",
  starting: "warning",
  running: "primary",
  succeeded: "success",
  failed: "danger",
  stopped: "warning",
};

type Run = {
  id: string;
  name: string;
  status: string;
  config: Record<string, unknown>;
  best_metric: { value?: number } | null;
};

export default function ExperimentsPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [nlResult, setNlResult] = useState<Run[] | null>(null);
  const [comparing, setComparing] = useState(false);

  const runs = useQuery({
    queryKey: ["runs", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/runs", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data as Run[];
    },
  });

  const rows = nlResult ?? runs.data ?? [];

  function toggle(id: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  return (
    <div className="mx-auto max-w-6xl">
      <div className="mb-5 flex items-center justify-between">
        <h1 className="text-xl font-semibold text-fg">Experiments</h1>
        <Button
          disabled={selected.size < 2}
          onClick={() => setComparing(true)}
          title={selected.size < 2 ? "Select at least two runs" : "Compare selected runs"}
        >
          Compare ({selected.size})
        </Button>
      </div>

      <NlSearchBar
        projectId={projectId}
        onResult={setNlResult}
        onClear={() => setNlResult(null)}
        active={nlResult !== null}
      />

      <Card className="mt-4 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-white/8 text-xs text-fg-muted">
              <th className="w-8 px-3 py-2.5"></th>
              <th className="px-3 py-2.5 font-medium">run</th>
              <th className="px-3 py-2.5 font-medium">status</th>
              <th className="px-3 py-2.5 font-medium">lr</th>
              <th className="px-3 py-2.5 font-medium">epochs</th>
              <th className="px-3 py-2.5 font-medium">best</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((run) => (
              <tr key={run.id} className="border-b border-white/5 hover:bg-white/4">
                <td className="px-3 py-2">
                  <input
                    type="checkbox"
                    checked={selected.has(run.id)}
                    onChange={() => toggle(run.id)}
                    className="accent-primary"
                  />
                </td>
                <td className="px-3 py-2 text-fg">{run.name}</td>
                <td className="px-3 py-2">
                  <Badge tone={STATUS_TONE[run.status] ?? "default"}>{run.status}</Badge>
                </td>
                <td className="px-3 py-2 font-mono text-xs text-fg-secondary">
                  {String(run.config.lr ?? "—")}
                </td>
                <td className="px-3 py-2 font-mono text-xs text-fg-secondary">
                  {String(run.config.epochs ?? "—")}
                </td>
                <td className="px-3 py-2 font-mono text-xs text-accent">
                  {run.best_metric?.value != null ? run.best_metric.value.toFixed(4) : "—"}
                </td>
              </tr>
            ))}
            {rows.length === 0 && (
              <tr>
                <td colSpan={6} className="px-3 py-8 text-center text-sm text-fg-muted">
                  {nlResult !== null ? "No runs match that search." : "No runs yet."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </Card>

      {comparing && (
        <CompareDrawer
          projectId={projectId}
          runIds={[...selected]}
          onClose={() => setComparing(false)}
        />
      )}
    </div>
  );
}

function NlSearchBar({
  projectId,
  onResult,
  onClear,
  active,
}: {
  projectId: string;
  onResult: (runs: Run[]) => void;
  onClear: () => void;
  active: boolean;
}) {
  const [error, setError] = useState<string | null>(null);
  const search = useMutation({
    mutationFn: async (question: string) => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/nl-search", {
        params: { path: { project_id: projectId } },
        body: { question },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      setError(null);
      onResult(data.runs as Run[]);
    },
    onError: (err) => setError(errorMessage(err)),
  });

  return (
    <div>
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          const q = String(new FormData(e.currentTarget).get("q")).trim();
          if (q) search.mutate(q);
        }}
      >
        <Input
          name="q"
          placeholder="Search in plain English — e.g. 'runs where lr < 0.01 and best above 0.9'"
        />
        <Button type="submit" disabled={search.isPending}>
          {search.isPending ? "…" : "Search"}
        </Button>
        {active && (
          <Button variant="ghost" onClick={onClear} type="button">
            Clear
          </Button>
        )}
      </form>
      <ErrorText>{error}</ErrorText>
    </div>
  );
}

type Comparison = {
  config_diff: { key: string; values: Record<string, unknown> }[];
  metric_deltas: { key: string; finals: Record<string, number> }[];
  narrative: {
    summary: string;
    changed_hyperparameters: string[];
    overfitting_notes: string;
  } | null;
};

function CompareDrawer({
  projectId,
  runIds,
  onClose,
}: {
  projectId: string;
  runIds: string[];
  onClose: () => void;
}) {
  const comparison = useQuery({
    queryKey: ["compare", projectId, runIds],
    queryFn: async () => {
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/runs/compare", {
        params: { path: { project_id: projectId } },
        body: { run_ids: runIds },
      });
      if (error) throw error;
      return data as Comparison;
    },
  });

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/50" onClick={onClose}>
      <motion.div
        initial={{ x: 40, opacity: 0 }}
        animate={{ x: 0, opacity: 1 }}
        className="h-full w-[520px] overflow-y-auto border-l border-white/10 bg-surface p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-semibold text-fg">Compare {runIds.length} runs</h2>
          <button onClick={onClose} className="text-fg-muted hover:text-fg">
            ✕
          </button>
        </div>

        {comparison.isLoading && <p className="text-sm text-fg-muted">Analyzing…</p>}

        {comparison.data?.narrative && (
          <Card className="mb-4 border-primary/30 p-4">
            <h3 className="mb-2 text-sm font-medium text-primary">AI analysis</h3>
            <div className="markdown-body text-sm">
              <ReactMarkdown>{comparison.data.narrative.summary}</ReactMarkdown>
            </div>
            {comparison.data.narrative.changed_hyperparameters.length > 0 && (
              <p className="mt-2 text-xs text-fg-secondary">
                Changed:{" "}
                {comparison.data.narrative.changed_hyperparameters.map((h) => (
                  <span key={h} className="mr-1 font-mono text-accent">
                    {h}
                  </span>
                ))}
              </p>
            )}
            <p className="mt-2 text-xs text-fg-muted">
              {comparison.data.narrative.overfitting_notes}
            </p>
          </Card>
        )}

        {comparison.data && (
          <>
            <h3 className="mb-2 text-sm font-medium text-fg-secondary">Config diff</h3>
            {comparison.data.config_diff.length === 0 ? (
              <p className="mb-4 text-xs text-fg-muted">Configs are identical.</p>
            ) : (
              <Card className="mb-4 overflow-x-auto p-3">
                <table className="w-full text-left text-xs">
                  <tbody>
                    {comparison.data.config_diff.map((d) => (
                      <tr key={d.key} className="border-b border-white/5">
                        <td className="py-1 pr-3 font-mono text-fg">{d.key}</td>
                        {runIds.map((rid) => (
                          <td key={rid} className="py-1 pr-3 text-fg-secondary">
                            {String(d.values[rid] ?? "—")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card>
            )}

            <h3 className="mb-2 text-sm font-medium text-fg-secondary">Final metrics</h3>
            <Card className="overflow-x-auto p-3">
              <table className="w-full text-left text-xs">
                <tbody>
                  {comparison.data.metric_deltas.map((m) => (
                    <tr key={m.key} className="border-b border-white/5">
                      <td className="py-1 pr-3 font-mono text-fg">{m.key}</td>
                      {runIds.map((rid) => (
                        <td key={rid} className="py-1 pr-3 font-mono text-accent">
                          {m.finals[rid] != null ? m.finals[rid].toFixed(4) : "—"}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </>
        )}
      </motion.div>
    </div>
  );
}
