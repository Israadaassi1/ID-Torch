"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

import { CompareResults } from "@/components/compare-results";
import { LiveRegion } from "@/components/live-region";
import { Badge, Button, Card, ErrorText, Input, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { studioSocket } from "@/lib/ws";

const STATUS_TONE: Record<string, Tone> = {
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
  const queryClient = useQueryClient();

  useEffect(() => {
    return studioSocket.subscribe(`project:${projectId}`, (envelope) => {
      if (envelope.event === "run.status" || envelope.event === "run.created") {
        void queryClient.invalidateQueries({ queryKey: ["runs", projectId] });
      }
    });
  }, [projectId, queryClient]);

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

  // Search results are a snapshot: show each match as the live list has it.
  const rows =
    nlResult?.map((found) => runs.data?.find((r) => r.id === found.id) ?? found) ??
    runs.data ??
    [];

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
          runNames={Object.fromEntries((runs.data ?? []).map((r) => [r.id, r.name]))}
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
  const [announce, setAnnounce] = useState("");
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
      const runs = data.runs as Run[];
      setAnnounce(
        runs.length === 0
          ? "No runs matched."
          : `Found ${runs.length} matching run${runs.length === 1 ? "" : "s"}.`,
      );
      onResult(runs);
    },
    onError: (err) => setError(errorMessage(err)),
  });

  return (
    <div>
      <LiveRegion message={announce} />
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
  significance: {
    key: string;
    group_a_mean: number;
    group_b_mean: number;
    p_value: number;
    significant: boolean;
  }[];
};

function CompareDrawer({
  projectId,
  runIds,
  runNames,
  onClose,
}: {
  projectId: string;
  runIds: string[];
  runNames: Record<string, string>;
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
        className="h-full w-[640px] max-w-full overflow-y-auto border-l border-white/10 bg-surface p-6"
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

        {comparison.data && comparison.data.significance.length > 0 && (
          <Card className="mb-4 p-4">
            <h3 className="mb-2 text-sm font-medium text-fg-secondary">
              Significance (2 groups × ≥3 seeds, Welch&apos;s t-test)
            </h3>
            <div className="flex flex-col gap-1.5">
              {comparison.data.significance.map((s) => (
                <div key={s.key} className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-mono text-fg-secondary">{s.key}</span>
                  <span className="text-fg-muted">
                    {s.group_a_mean.toFixed(4)} vs {s.group_b_mean.toFixed(4)}
                  </span>
                  <Badge tone={s.significant ? "success" : "default"}>
                    p={s.p_value.toFixed(4)}
                    {s.significant ? " — significant" : " — not significant"}
                  </Badge>
                </div>
              ))}
            </div>
          </Card>
        )}

        {comparison.data && (
          <CompareResults
            runIds={runIds}
            runNames={runNames}
            configDiff={comparison.data.config_diff}
            metricDeltas={comparison.data.metric_deltas}
          />
        )}
      </motion.div>
    </div>
  );
}
