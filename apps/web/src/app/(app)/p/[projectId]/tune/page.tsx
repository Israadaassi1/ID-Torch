"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

import { HpoCharts } from "@/components/hpo-charts";
import { LiveRegion } from "@/components/live-region";
import { Badge, Button, Card, ErrorText, Input, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { formatAxisValue, type Trial } from "@/lib/hpo";
import { studioSocket } from "@/lib/ws";

const STUDY_TONE: Record<string, Tone> = {
  queued: "default",
  running: "primary",
  completed: "success",
  failed: "danger",
};

export default function TunePage() {
  const { projectId } = useParams<{ projectId: string }>();
  const queryClient = useQueryClient();
  // Kept here, not inside NewStudy: that component's own root swaps between
  // a <div> and a <Card> depending on whether the form is open, and a
  // <LiveRegion> that unmounts and remounts already-populated in the same
  // render isn't guaranteed to be announced (see live-region.tsx). This
  // parent's root never changes shape, so the region stays mounted.
  const [announce, setAnnounce] = useState("");

  useEffect(() => {
    return studioSocket.subscribe(`project:${projectId}`, (envelope) => {
      if (envelope.event.startsWith("hpo.")) {
        void queryClient.invalidateQueries({ queryKey: ["hpo-studies", projectId] });
        void queryClient.invalidateQueries({ queryKey: ["hpo-trials"] });
      }
    });
  }, [projectId, queryClient]);

  return (
    <div className="mx-auto flex max-w-4xl flex-col gap-8">
      <LiveRegion message={announce} />
      <div>
        <h1 className="mb-1 text-xl font-semibold text-fg">Hyperparameter Tuning</h1>
        <p className="text-sm text-fg-secondary">
          Launch an Optuna sweep over learning rate and architecture; the best
          trial is promoted with an AI-written recommendation.
        </p>
      </div>
      <NewStudy projectId={projectId} onAnnounce={setAnnounce} />
      <StudyList projectId={projectId} onAnnounce={setAnnounce} />
    </div>
  );
}

function NewStudy({
  projectId,
  onAnnounce,
}: {
  projectId: string;
  onAnnounce: (message: string) => void;
}) {
  const queryClient = useQueryClient();
  const [open, setOpen] = useState(false);
  const [datasetId, setDatasetId] = useState("");
  const [versionId, setVersionId] = useState("");
  const [error, setError] = useState<string | null>(null);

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

  const versions = useQuery({
    queryKey: ["versions", datasetId],
    enabled: !!datasetId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/datasets/{dataset_id}/versions", {
        params: { path: { dataset_id: datasetId } },
      });
      if (error) throw error;
      return data.filter((v) => v.status === "ready");
    },
  });

  const create = useMutation({
    mutationFn: async (form: FormData) => {
      const { error } = await api.POST("/api/v1/projects/{project_id}/hpo-studies", {
        params: { path: { project_id: projectId } },
        body: {
          name: String(form.get("name")),
          dataset_version_id: versionId,
          direction: String(form.get("direction")) as "maximize" | "minimize",
          algorithm: String(form.get("algorithm")) as "tpe" | "random" | "grid",
          pruner: String(form.get("pruner")) as "none" | "median" | "asha",
          max_trials: Number(form.get("max_trials")),
          label_column: String(form.get("label_column")) || "label",
        },
      });
      if (error) throw error;
    },
    onSuccess: (_data, form) => {
      setOpen(false);
      setError(null);
      onAnnounce(`Launched tuning sweep ${String(form.get("name"))}.`);
      void queryClient.invalidateQueries({ queryKey: ["hpo-studies", projectId] });
    },
    onError: (e) => setError(errorMessage(e)),
  });

  if (!open) {
    return (
      <div>
        <Button onClick={() => setOpen(true)}>New sweep</Button>
      </div>
    );
  }

  return (
    <Card className="p-5">
      <form
        className="flex flex-col gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (!versionId) {
            setError("Pick a ready dataset version.");
            return;
          }
          create.mutate(new FormData(e.currentTarget));
        }}
      >
        <div className="flex gap-2">
          <Input name="name" placeholder="Sweep name — e.g. lr-search" required autoFocus />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <select
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2.5 text-sm text-fg-secondary"
            value={datasetId}
            onChange={(e) => {
              setDatasetId(e.target.value);
              setVersionId("");
            }}
            required
          >
            <option value="" disabled>
              Dataset…
            </option>
            {datasets.data?.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
          <select
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2.5 text-sm text-fg-secondary"
            value={versionId}
            onChange={(e) => setVersionId(e.target.value)}
            disabled={!datasetId}
            required
          >
            <option value="" disabled>
              {datasetId ? "Version…" : "Pick a dataset first"}
            </option>
            {versions.data?.map((v) => (
              <option key={v.id} value={v.id}>
                v{v.version}
              </option>
            ))}
          </select>
        </div>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
          <select
            name="algorithm"
            defaultValue="tpe"
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2.5 text-sm text-fg-secondary"
          >
            <option value="tpe">TPE</option>
            <option value="random">Random</option>
            <option value="grid">Grid</option>
          </select>
          <select
            name="pruner"
            defaultValue="none"
            title="Early-stop a trial whose per-epoch validation accuracy is already clearly behind its peers"
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2.5 text-sm text-fg-secondary"
          >
            <option value="none">No pruning</option>
            <option value="median">Median pruning</option>
            <option value="asha">ASHA pruning</option>
          </select>
          <select
            name="direction"
            defaultValue="maximize"
            className="rounded-lg border border-white/10 bg-elevated px-3 py-2.5 text-sm text-fg-secondary"
          >
            <option value="maximize">Maximize</option>
            <option value="minimize">Minimize</option>
          </select>
          <Input name="max_trials" type="number" min={1} max={100} defaultValue={10} />
          <Input name="label_column" placeholder="label" defaultValue="label" />
        </div>
        <div className="flex gap-2">
          <Button type="submit" disabled={create.isPending}>
            {create.isPending ? "Launching…" : "Launch sweep"}
          </Button>
          <Button type="button" variant="ghost" onClick={() => setOpen(false)}>
            Cancel
          </Button>
        </div>
        <ErrorText>{error}</ErrorText>
      </form>
    </Card>
  );
}

function StudyList({
  projectId,
  onAnnounce,
}: {
  projectId: string;
  onAnnounce: (message: string) => void;
}) {
  const studies = useQuery({
    queryKey: ["hpo-studies", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/hpo-studies", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
    refetchInterval: (q) =>
      (q.state.data ?? []).some((s) => s.status === "running" || s.status === "queued")
        ? 3000
        : false,
  });

  if (studies.data?.length === 0) {
    return (
      <Card className="p-6 text-center text-sm text-fg-secondary">
        No sweeps yet. Launch one to search for a better configuration.
      </Card>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {studies.data?.map((s) => (
        <StudyCard key={s.id} study={s} projectId={projectId} onAnnounce={onAnnounce} />
      ))}
    </div>
  );
}

type Study = {
  id: string;
  name: string;
  status: string;
  algorithm: string;
  max_trials: number;
  best_params: Record<string, unknown> | null;
  best_value: number | null;
  summary_md: string | null;
  objective: Record<string, unknown>;
};

function StudyCard({
  study,
  projectId,
  onAnnounce,
}: {
  study: Study;
  projectId: string;
  onAnnounce: (message: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const direction = String(study.objective.direction ?? "maximize");
  const pruner = String(study.objective.pruner ?? "none");

  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
      <Card className="p-4">
        <button
          className="flex w-full items-center justify-between text-left"
          onClick={() => setExpanded((v) => !v)}
        >
          <div className="flex items-center gap-2">
            <span className="font-medium text-fg">{study.name}</span>
            <Badge tone={STUDY_TONE[study.status] ?? "default"}>{study.status}</Badge>
            <span className="text-xs text-fg-muted">
              {study.algorithm} · {study.max_trials} trials · {direction}
              {pruner !== "none" && ` · ${pruner} pruning`}
            </span>
          </div>
          {study.best_value != null && (
            <span className="font-mono text-sm text-accent">
              {study.best_value.toFixed(4)}
            </span>
          )}
        </button>

        {study.best_params && (
          <div className="mt-2 flex flex-wrap gap-1.5">
            {Object.entries(study.best_params).map(([k, v]) => (
              <span
                key={k}
                className="rounded-md bg-elevated px-2 py-0.5 font-mono text-[11px] text-fg-secondary"
              >
                {k}={typeof v === "number" ? formatAxisValue(v) : String(v)}
              </span>
            ))}
          </div>
        )}

        {study.status === "completed" && study.best_params && (
          <PromoteAction
            studyId={study.id}
            studyName={study.name}
            projectId={projectId}
            onAnnounce={onAnnounce}
          />
        )}

        {study.summary_md && (
          <div className="markdown-body mt-3 rounded-lg border border-primary/20 bg-primary/5 p-3 text-sm">
            <ReactMarkdown>{study.summary_md}</ReactMarkdown>
          </div>
        )}

        {expanded && <TrialsTable studyId={study.id} direction={direction} />}
      </Card>
    </motion.div>
  );
}

function PromoteAction({
  studyId,
  studyName,
  projectId,
  onAnnounce,
}: {
  studyId: string;
  studyName: string;
  projectId: string;
  onAnnounce: (message: string) => void;
}) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [modelId, setModelId] = useState("");

  const models = useQuery({
    queryKey: ["models", projectId],
    enabled: open,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/models", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const chosenModel = modelId || models.data?.[0]?.id || "";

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

  const promote = useMutation({
    mutationFn: async () => {
      // Versions are returned newest-first — [0] is the model's latest.
      const version = versions.data?.[0];
      if (!version) throw new Error("That model has no version yet.");
      const { data, error } = await api.POST("/api/v1/hpo-studies/{study_id}/promote", {
        params: { path: { study_id: studyId } },
        body: { model_version_id: version.id },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (run) => {
      setOpen(false);
      onAnnounce(`Promoted ${studyName}'s best config to run ${run.name}.`);
      router.push(`/p/${projectId}/train?run=${run.id}`);
    },
  });

  if (!open) {
    return (
      <div className="mt-2">
        <Button variant="ghost" onClick={() => setOpen(true)}>
          Promote to run
        </Button>
      </div>
    );
  }

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2">
      <select
        value={chosenModel}
        onChange={(e) => setModelId(e.target.value)}
        className="rounded-lg border border-white/10 bg-elevated px-3 py-1.5 text-sm text-fg"
      >
        {models.data?.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name}
          </option>
        ))}
        {models.data?.length === 0 && <option value="">no model in this project yet</option>}
      </select>
      <Button
        onClick={() => promote.mutate()}
        disabled={promote.isPending || !chosenModel}
      >
        {promote.isPending ? "Launching…" : "Launch run"}
      </Button>
      <Button variant="ghost" onClick={() => setOpen(false)}>
        Cancel
      </Button>
      <ErrorText>{promote.error ? errorMessage(promote.error) : null}</ErrorText>
    </div>
  );
}

function TrialsTable({ studyId, direction }: { studyId: string; direction: string }) {
  const trials = useQuery({
    queryKey: ["hpo-trials", studyId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/hpo-studies/{study_id}/trials", {
        params: { path: { study_id: studyId } },
      });
      if (error) throw error;
      return data;
    },
  });

  const best =
    trials.data && trials.data.length > 0
      ? trials.data.reduce(
          (acc, t) =>
            t.value == null
              ? acc
              : acc == null
                ? t.value
                : direction === "minimize"
                  ? Math.min(acc, t.value)
                  : Math.max(acc, t.value),
          null as number | null,
        )
      : null;

  return (
    <div className="mt-3 border-t border-white/8 pt-3">
      {trials.data && (
        <div className="mb-4">
          <HpoCharts
            trials={trials.data as Trial[]}
            direction={direction === "minimize" ? "minimize" : "maximize"}
          />
        </div>
      )}
      <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead>
          <tr className="text-fg-muted">
            <th className="py-1 pr-3 font-medium">#</th>
            <th className="py-1 pr-3 font-medium">params</th>
            <th className="py-1 pr-3 font-medium">value</th>
            <th className="py-1 font-medium">state</th>
          </tr>
        </thead>
        <tbody>
          {trials.data?.map((t) => (
            <tr key={t.number} className="border-t border-white/5">
              <td className="py-1 pr-3 font-mono text-fg-secondary">{t.number}</td>
              <td className="py-1 pr-3 font-mono text-fg-secondary">
                {Object.entries(t.params)
                  .map(([k, v]) => `${k}=${typeof v === "number" ? formatAxisValue(v) : v}`)
                  .join(" ")}
              </td>
              <td
                className={`py-1 pr-3 font-mono ${
                  t.value != null && t.value === best ? "text-accent" : "text-fg-secondary"
                }`}
              >
                {t.value != null ? t.value.toFixed(4) : "—"}
              </td>
              <td className="py-1 text-fg-muted">{t.state}</td>
            </tr>
          ))}
          {trials.data?.length === 0 && (
            <tr>
              <td colSpan={4} className="py-3 text-center text-fg-muted">
                No trials recorded.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      </div>
    </div>
  );
}
