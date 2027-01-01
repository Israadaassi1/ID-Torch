"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useParams, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";

import { LineChart, type Series } from "@/components/line-chart";
import { LiveRegion, runStatusMessage } from "@/components/live-region";
import { RunProgressCard } from "@/components/run-progress";
import { RunProvenance } from "@/components/run-provenance";
import { Discussion } from "@/components/discussion";
import { DiagnosisCard } from "@/components/run-diagnosis";
import { Badge, Button, Card, ErrorText, Input, type Tone } from "@/components/ui";
import { modalityForTask } from "@/lib/task-modality";
import { api, errorMessage } from "@/lib/api/client";
import { runControlError } from "@/lib/run-controls";
import { LOG_PAGE_SIZE, fetchAllLogs, mergeLogs, tailLines } from "@/lib/log-pages";
import { resolveSelection, type Pick } from "@/lib/selection";
import { bestEpoch, runProgress, sysGauges, type LiveProgress } from "@/lib/training-progress";
import { studioSocket, type WsEnvelope } from "@/lib/ws";

/** Failures no diagnosis is queued for: the run's code did nothing wrong. */
const UNDIAGNOSED = new Set<unknown>(["time_limit", "sandbox_unavailable", "pretrained_unavailable"]);

const STATUS_TONE: Record<string, Tone> = {
  queued: "default",
  starting: "warning",
  running: "primary",
  succeeded: "success",
  failed: "danger",
  stopped: "warning",
  paused: "warning",
};

export default function TrainPage() {
  // useSearchParams needs a Suspense boundary or the production build fails.
  return (
    <Suspense>
      <TrainWorkspace />
    </Suspense>
  );
}

function TrainWorkspace() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  // `?run=<id>` (from a plan step's link) selects a run until the user picks another.
  const runFromUrl = useSearchParams().get("run");
  const [pick, setPick] = useState<Pick | null>(null);
  const selectedRun = resolveSelection(runFromUrl, pick);
  const setSelectedRun = (id: string) => setPick({ id, urlAtPick: runFromUrl });
  const [launching, setLaunching] = useState(false);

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
      return data;
    },
  });

  const active = runs.data?.find((r) => r.id === selectedRun) ?? runs.data?.[0] ?? null;

  return (
    <div className="@container">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 lg:@2xl:flex-row">
        <aside className="flex flex-col gap-3 lg:@2xl:w-72 lg:@2xl:shrink-0">
          <div className="flex items-center justify-between">
            <h1 className="text-sm font-semibold text-fg">Training runs</h1>
            <Button variant="ghost" onClick={() => setLaunching((v) => !v)}>
              {launching ? "×" : "+"}
            </Button>
          </div>
          {launching && (
            <LaunchPanel
              projectId={projectId}
              onLaunched={(id) => {
                setLaunching(false);
                setSelectedRun(id);
                void queryClient.invalidateQueries({ queryKey: ["runs", projectId] });
              }}
            />
          )}
          <ul className="flex flex-col gap-1 max-h-48 overflow-y-auto lg:@2xl:max-h-none lg:@2xl:overflow-visible">
            {runs.data?.map((run) => (
              <li key={run.id}>
                <button
                  onClick={() => setSelectedRun(run.id)}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                    run.id === active?.id
                      ? "bg-primary/15 text-primary"
                      : "text-fg-secondary hover:bg-white/5 hover:text-fg"
                  }`}
                >
                  <span className="truncate">{run.name}</span>
                  <Badge tone={STATUS_TONE[run.status] ?? "default"}>{run.status}</Badge>
                </button>
              </li>
            ))}
            {runs.data?.length === 0 && !launching && (
              <li className="text-sm text-fg-muted">No runs yet — launch one.</li>
            )}
          </ul>
        </aside>
        {/* A `div`, not `main`: the app shell (`layout.tsx`) already owns the
            page's one `<main>` landmark. */}
        <div className="min-w-0 lg:@2xl:flex-1">
          {active ? (
            <RunDetail
              key={active.id}
              projectId={projectId}
              runId={active.id}
              onReproduced={(id) => {
                setSelectedRun(id);
                void queryClient.invalidateQueries({ queryKey: ["runs", projectId] });
              }}
            />
          ) : (
            <Card className="p-10 text-center text-sm text-fg-secondary">
              Launch a training run to watch it live.
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function LaunchPanel({
  projectId,
  onLaunched,
}: {
  projectId: string;
  onLaunched: (runId: string) => void;
}) {
  const [modelId, setModelId] = useState<string>("");
  const [datasetId, setDatasetId] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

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

  const chosenModel = modelId || models.data?.[0]?.id || "";
  const chosenModelTask = models.data?.find((m) => m.id === chosenModel)?.task;
  const modality = modalityForTask(chosenModelTask);
  const isTabular = modality === "tabular";

  const versions = useQuery({
    queryKey: ["model-versions", chosenModel],
    enabled: !!chosenModel,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/models/{model_id}/versions", {
        params: { path: { model_id: chosenModel } },
      });
      if (error) throw error;
      return data;
    },
  });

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

  const compatible = datasets.data?.filter((d) => d.modality === modality) ?? [];
  const chosenDataset = datasetId || compatible[0]?.id || "";

  const datasetVersions = useQuery({
    queryKey: ["versions", chosenDataset],
    enabled: !!chosenDataset,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/datasets/{dataset_id}/versions", {
        params: { path: { dataset_id: chosenDataset } },
      });
      if (error) throw error;
      return data;
    },
  });

  const launch = useMutation({
    mutationFn: async (form: FormData) => {
      const modelVersion = versions.data?.[0];
      const datasetVersion = datasetVersions.data?.find((v) => v.status === "ready");
      if (!modelVersion || !datasetVersion) {
        throw new Error(`Pick a model and a ready ${modality} dataset first.`);
      }
      const { data, error } = await api.POST("/api/v1/projects/{project_id}/runs", {
        params: { path: { project_id: projectId } },
        body: {
          model_version_id: modelVersion.id,
          dataset_version_id: datasetVersion.id,
          seed: 42,
          config: {
            epochs: Number(form.get("epochs") ?? 5),
            lr: Number(form.get("lr") ?? 0.001),
            batch_size: Number(form.get("batch_size") ?? 32),
            val_fraction: 0.2,
            label_column: String(form.get("label_column") || "label"),
            task: chosenModelTask === "tabular_regression" ? "regression" : "classification",
            early_stop_patience: form.get("early_stop_patience")
              ? Number(form.get("early_stop_patience"))
              : null,
          },
        },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (run) => {
      setError(null);
      onLaunched(run.id);
    },
    onError: (err) =>
      setError(err instanceof Error ? err.message : errorMessage(err)),
  });

  return (
    <Card className="flex flex-col gap-2 p-3">
      <form
        className="flex flex-col gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          launch.mutate(new FormData(e.currentTarget));
        }}
      >
        <label className="text-xs text-fg-muted">Model</label>
        <select
          value={chosenModel}
          onChange={(e) => {
            setModelId(e.target.value);
            setDatasetId(""); // the compatible dataset list changes with the model's task
          }}
          className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
        >
          {models.data?.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
            </option>
          ))}
        </select>
        <label className="text-xs text-fg-muted">Dataset ({modality})</label>
        <select
          value={chosenDataset}
          onChange={(e) => setDatasetId(e.target.value)}
          className="rounded-lg border border-white/10 bg-elevated px-3 py-2 text-sm text-fg"
        >
          {compatible.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
          {compatible.length === 0 && <option value="">no {modality} dataset yet</option>}
        </select>
        <div className="grid grid-cols-3 gap-2">
          <Input name="epochs" type="number" defaultValue={5} min={1} title="epochs" />
          <Input name="lr" type="number" step="any" defaultValue={0.001} title="learning rate" />
          <Input name="batch_size" type="number" defaultValue={32} min={1} title="batch size" />
        </div>
        {chosenModelTask === "seq2seq" ? (
          <>
            <label className="text-xs text-fg-muted">
              Target column (the dataset needs a source column too)
            </label>
            <Input key="target" name="label_column" defaultValue="target" title="target column" />
          </>
        ) : (
          isTabular && (
            <Input key="label" name="label_column" defaultValue="label" title="label column" />
          )
        )}
        <label className="text-xs text-fg-muted">
          Early stop patience (epochs without improvement, optional)
        </label>
        <Input
          name="early_stop_patience"
          type="number"
          min={1}
          max={100}
          placeholder="off"
          title="early stop patience"
        />
        <Button type="submit" disabled={launch.isPending || compatible.length === 0}>
          {launch.isPending ? "Launching…" : "Launch training"}
        </Button>
        <ErrorText>{error}</ErrorText>
      </form>
    </Card>
  );
}

type MetricPoint = { step: number; split: string; name: string; value: number };

function RunDetail({
  projectId,
  runId,
  onReproduced,
}: {
  projectId: string;
  runId: string;
  onReproduced: (runId: string) => void;
}) {
  const queryClient = useQueryClient();
  const [livePoints, setLivePoints] = useState<MetricPoint[]>([]);
  const [liveLogs, setLiveLogs] = useState<{ seq: number; line: string }[]>([]);
  const [liveProgress, setLiveProgress] = useState<LiveProgress | null>(null);
  const logBox = useRef<HTMLDivElement>(null);
  const followLogs = useRef(true);

  const run = useQuery({
    queryKey: ["run", runId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/runs/{run_id}", {
        params: { path: { run_id: runId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const metrics = useQuery({
    queryKey: ["run-metrics", runId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/runs/{run_id}/metrics", {
        params: { path: { run_id: runId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const logs = useQuery({
    queryKey: ["run-logs", runId],
    // The API caps each response, so a long run needs several pages.
    queryFn: () =>
      fetchAllLogs(async (afterSeq) => {
        const { data, error } = await api.GET("/api/v1/runs/{run_id}/logs", {
          params: { path: { run_id: runId }, query: { after_seq: afterSeq, limit: LOG_PAGE_SIZE } },
        });
        if (error) throw error;
        return {
          lines: data.lines.map((l) => ({ seq: l.seq as number, line: l.line as string })),
          last_seq: data.last_seq,
        };
      }),
  });

  useEffect(() => {
    const handler = (envelope: WsEnvelope) => {
      const data = envelope.data as Record<string, unknown>;
      if (data.run_id !== runId) return;
      if (envelope.event === "run.metrics") {
        setLivePoints((prev) => [...prev, ...(data.points as MetricPoint[])]);
      } else if (envelope.event === "run.progress") {
        setLiveProgress(data as unknown as LiveProgress);
      } else if (envelope.event === "run.log") {
        setLiveLogs((prev) => [
          ...prev,
          { seq: data.seq as number, line: data.line as string },
        ]);
      } else if (envelope.event === "run.status") {
        setLiveProgress(null); // from before a pause, or the end
        void queryClient.invalidateQueries({ queryKey: ["run", runId] });
        void queryClient.invalidateQueries({ queryKey: ["run-metrics", runId] });
        void queryClient.invalidateQueries({ queryKey: ["run-logs", runId] });
      }
    };
    return studioSocket.subscribe(`project:${projectId}`, handler);
  }, [projectId, runId, queryClient]);

  // Not scrollIntoView: that also scrolls the page down to the log box.
  useEffect(() => {
    const box = logBox.current;
    if (box && followLogs.current) box.scrollTop = box.scrollHeight;
  }, [liveLogs, logs.data]);

  const stop = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/runs/{run_id}/stop", {
        params: { path: { run_id: runId } },
      });
      if (error) throw error;
    },
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["run", runId] }),
  });

  const pause = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/runs/{run_id}/pause", {
        params: { path: { run_id: runId } },
      });
      if (error) throw error;
    },
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["run", runId] }),
  });

  const resume = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/runs/{run_id}/resume", {
        params: { path: { run_id: runId } },
      });
      if (error) throw error;
    },
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["run", runId] }),
  });

  const reproduce = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/runs/{run_id}/reproduce", {
        params: { path: { run_id: runId } },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (run) => onReproduced(run.id),
  });

  // Merge REST backfill + live WS points into chart series.
  const merged = new Map<string, Map<number, number>>();
  for (const s of metrics.data ?? []) {
    const key = `${s.split}/${s.name}`;
    const m = merged.get(key) ?? new Map<number, number>();
    for (const [step, value] of s.points) m.set(step, value);
    merged.set(key, m);
  }
  for (const p of livePoints) {
    const key = `${p.split}/${p.name}`;
    const m = merged.get(key) ?? new Map<number, number>();
    m.set(p.step, p.value);
    merged.set(key, m);
  }
  const seriesFor = (keys: string[]): Series[] =>
    keys
      .filter((k) => merged.has(k))
      .map((k) => ({
        label: k,
        points: [...(merged.get(k) ?? new Map())]
          .map(([step, value]) => [step, value] as [number, number])
          .sort((a, b) => a[0] - b[0]),
      }));

  const lossSeries = seriesFor(["train/loss", "val/loss"]);
  const accSeries = seriesFor([
    "val/accuracy",
    "val/mse",
    "val/miou",
    "val/pixel_accuracy",
    "val/map50",
    "val/token_accuracy",
    "val/exact_match",
  ]);

  const dedupedLogs = mergeLogs(logs.data?.lines ?? [], liveLogs);
  const { shown: shownLogs, hidden: hiddenLogs } = tailLines(dedupedLogs);

  const status = run.data?.status ?? "…";
  const isActive = status === "running" || status === "starting" || status === "queued";
  const canPause = status === "running" || status === "starting";
  const canResume = status === "paused";
  // Only one control runs at a time (the buttons are mutually exclusive on
  // status), so the first error present is the one to show.
  const controlError = runControlError({
    stop: stop.error,
    pause: pause.error,
    resume: resume.error,
  });
  const isFinished = status === "succeeded" || status === "failed" || status === "stopped";

  return (
    <div className="flex flex-col gap-4">
      <LiveRegion message={runStatusMessage(run.data?.name, run.data?.status)} />
      <div className="flex items-center gap-3 flex-wrap">
        <h2 className="text-lg font-semibold text-fg min-w-0 break-words">{run.data?.name}</h2>
        <Badge tone={STATUS_TONE[status] ?? "default"}>{status}</Badge>
        {run.data?.best_metric && (
          <span className="text-sm text-fg-secondary">
            best {run.data.best_metric.name as string}:{" "}
            <strong className="text-success">
              {Number(run.data.best_metric.value).toFixed(4)}
            </strong>
          </span>
        )}
        <div className="ml-auto flex gap-2">
          {canResume && (
            <Button onClick={() => resume.mutate()} disabled={resume.isPending}>
              {resume.isPending ? "Resuming…" : "Resume"}
            </Button>
          )}
          {canPause && (
            <Button
              variant="ghost"
              onClick={() => pause.mutate()}
              disabled={pause.isPending}
            >
              Pause
            </Button>
          )}
          {isFinished && (
            <Button
              variant="ghost"
              title="Re-run with the same model version, dataset version, config and seed"
              onClick={() => reproduce.mutate()}
              disabled={reproduce.isPending}
            >
              {reproduce.isPending ? "Reproducing…" : "Reproduce"}
            </Button>
          )}
          {isActive && (
            <Button
              variant="danger"
              onClick={() => stop.mutate()}
              disabled={stop.isPending}
            >
              Stop
            </Button>
          )}
        </div>
      </div>

      {/* Pause/resume/stop each `throw` on a rejected call, which leaves the
          reason in react-query's `.error` — but nothing rendered it, so a
          refused control (a 409 because the run already finished, say) failed
          completely silently. Success needs no announcement of its own: the
          status change is what matters and the LiveRegion above already reads
          it out via runStatusMessage. Failure is the half that was missing, and
          ErrorText carries role="alert" app-wide, so rendering it is also what
          announces it (R8.1). */}
      <ErrorText>{controlError}</ErrorText>

      {run.data && (
        <RunProvenance
          seed={run.data.seed}
          datasetVersionId={run.data.dataset_version_id}
          environment={run.data.environment}
          codeHash={run.data.code_hash}
        />
      )}

      {run.data?.failure && (
        <Card className="border-danger/30 p-4">
          <p className="mb-2 text-sm font-medium text-danger">Run failed</p>
          <pre className="overflow-x-auto font-mono text-xs text-fg-secondary">
            {(run.data.failure.tail as string[] | undefined)?.join("\n") ??
              JSON.stringify(run.data.failure)}
          </pre>
        </Card>
      )}

      <RunProgressCard
        status={status}
        progress={runProgress(
          merged,
          (run.data?.config as Record<string, unknown> | undefined)?.epochs,
          status,
        )}
        best={bestEpoch(merged, run.data?.best_metric?.name as string | undefined)}
        sys={sysGauges(merged)}
        live={liveProgress}
      />

      {/* Without a diagnosis to come, the card would wait for ever. */}
      {status === "failed" && !UNDIAGNOSED.has(run.data?.failure?.exit_code) && (
        <div className="empty:hidden overflow-x-auto break-words">
          <DiagnosisCard runId={runId} onApplied={onReproduced} />
        </div>
      )}
      <ErrorText>{reproduce.error ? errorMessage(reproduce.error) : null}</ErrorText>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="p-4">
          <h3 className="mb-2 text-sm font-medium text-fg-secondary">Loss</h3>
          <LineChart series={lossSeries} title="Loss" />
        </Card>
        <Card className="p-4">
          <h3 className="mb-2 text-sm font-medium text-fg-secondary">Validation</h3>
          <LineChart series={accSeries} title="Validation" />
        </Card>
      </div>

      <Card className="p-4">
        <h3 className="mb-2 text-sm font-medium text-fg-secondary">Logs</h3>
        <div
          ref={logBox}
          onScroll={(e) => {
            const box = e.currentTarget;
            followLogs.current = box.scrollHeight - box.scrollTop - box.clientHeight < 8;
          }}
          className="h-48 overflow-y-auto rounded-lg bg-base p-3 font-mono text-xs leading-relaxed text-fg-secondary">
          {(hiddenLogs > 0 || logs.data?.truncated) && (
            <div className="mb-2 text-fg-muted">
              {hiddenLogs > 0
                ? `Showing the latest ${shownLogs.length.toLocaleString()} of ${dedupedLogs.length.toLocaleString()} loaded lines.`
                : "Only the first part of a very long log was loaded."}
            </div>
          )}
          {shownLogs.map((l) => (
            <div key={l.seq}>{l.line}</div>
          ))}
          {dedupedLogs.length === 0 && <span className="text-fg-muted">no output yet</span>}
        </div>
      </Card>

      <div className="overflow-x-auto break-words">
        <Discussion projectId={projectId} targetType="run" targetId={runId} />
      </div>
    </div>
  );
}
