"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import { useParams, useRouter } from "next/navigation";
import { Fragment, useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";

import { HpoCharts } from "@/components/hpo-charts";
import { LiveRegion } from "@/components/live-region";
import { Badge, Button, Card, ErrorText, Input, type Tone } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { formatAxisValue, type Trial } from "@/lib/hpo";
import { modalityForTask } from "@/lib/task-modality";
import { studioSocket } from "@/lib/ws";

const SELECT =
  "w-full min-w-0 rounded-lg border border-white/10 bg-elevated px-3 py-2.5 text-sm text-fg-secondary disabled:opacity-50";
const FIELD = "flex min-w-0 flex-col gap-1 text-xs text-fg-muted";

/** The search-space form, as typed. Defaults match the server's own. */
const DEFAULT_SPACE = {
  lr: { on: true, low: "0.0001", high: "0.1" },
  epochs: { on: true, low: "5", high: "25" },
  batch_size: { on: false, choices: "16, 32, 64" },
  hidden_dim: { on: true, choices: "16, 32, 64, 128" },
};
type Space = typeof DEFAULT_SPACE;

const RANGES = [
  // Limits are RunConfig's (runs/router.py); the server has the final word.
  { key: "lr", label: "Learning rate", type: "loguniform", min: 0, max: undefined, step: "any" },
  { key: "epochs", label: "Epochs", type: "int", min: 1, max: 500, step: 1 },
] as const;
const CHOICES = [
  { key: "batch_size", label: "Batch size" },
  { key: "hidden_dim", label: "Hidden size" },
] as const;

/** Only the ticked parameters; hidden_dim exists only in the built-in network. */
function searchSpace(space: Space, ownModel: boolean) {
  const out: Record<string, unknown> = {};
  for (const { key, type } of RANGES) {
    const { on, low, high } = space[key];
    if (!on) continue;
    if (key === "lr" && !(Number(low) > 0 && Number(high) > 0)) {
      throw new Error("Learning rate: must be above 0.");
    }
    out[key] = { type, low: Number(low), high: Number(high) };
  }
  for (const { key, label } of CHOICES) {
    const { on, choices } = space[key];
    if (!on || (ownModel && key === "hidden_dim")) continue;
    const values = choices.split(/[\s,]+/).filter(Boolean).map(Number);
    if (values.length === 0 || !values.every((v) => Number.isInteger(v) && v >= 1 && v <= 4096)) {
      throw new Error(`${label}: whole numbers from 1 to 4096, separated by commas.`);
    }
    out[key] = { type: "categorical", choices: values };
  }
  return out;
}

function useModels(projectId: string) {
  return useQuery({
    queryKey: ["models", projectId],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/models", {
        params: { path: { project_id: projectId } },
      });
      if (error) throw error;
      return data;
    },
  });
}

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
      // hpo.created covers new sweeps; the job's own events also cover one
      // cancelled or lost before it could say anything itself.
      const sweepJob =
        envelope.event === "job.status_changed" &&
        (envelope.data as { kind?: string }).kind === "training.hpo_study";
      if (sweepJob || envelope.event.startsWith("hpo.")) {
        const listed = queryClient.invalidateQueries({ queryKey: ["hpo-studies", projectId] });
        void queryClient.invalidateQueries({ queryKey: ["hpo-trials"] });
        if (envelope.event !== "hpo.failed") return;
        // A cancelled sweep sends this too, so look before calling it a failure.
        void listed.then(() => {
          const id = (envelope.data as { study_id?: string }).study_id;
          const ended = queryClient
            .getQueryData<Study[]>(["hpo-studies", projectId])
            ?.find((s) => s.id === id);
          setAnnounce(
            ended && isCancelled(ended)
              ? "A tuning sweep was cancelled."
              : ended?.status === "failed"
                ? "A tuning sweep failed."
                : "A tuning sweep ended without a result.",
          );
        });
      }
    });
  }, [projectId, queryClient]);

  return (
    <div className="mx-auto flex max-w-4xl flex-col gap-8">
      <LiveRegion message={announce} />
      <div>
        <h1 className="mb-1 text-xl font-semibold text-fg">Hyperparameter Tuning</h1>
        <p className="text-sm text-fg-secondary">
          Try several hyperparameter settings, then promote the best one to a full
          training run.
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
  // null: not chosen, so follow the default. "": the built-in network.
  const [modelChoice, setModelChoice] = useState<string | null>(null);
  const [modelVersionChoice, setModelVersionChoice] = useState("");
  const [direction, setDirection] = useState<"maximize" | "minimize">("maximize");
  const [space, setSpace] = useState<Space>(DEFAULT_SPACE);
  const models = useModels(projectId);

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
      return data;
    },
    select: (all) => all.filter((v) => v.status === "ready"),
  });

  const modality = datasets.data?.find((d) => d.id === datasetId)?.modality;
  // Custom-code models have no known modality, so they are always offered.
  const compatible = (models.data ?? []).filter(
    (m) => !modality || m.task === "custom" || modalityForTask(m.task) === modality,
  );
  const builtinAllowed = !modality || modality === "tabular";
  const chosenByUser =
    modelChoice === "" ? builtinAllowed : compatible.some((m) => m.id === modelChoice);
  // Newest first, so the default is the newest model that fits.
  const modelId = modelChoice !== null && chosenByUser ? modelChoice : (compatible[0]?.id ?? "");
  const ownModel = modelId !== "";
  const task = compatible.find((m) => m.id === modelId)?.task;
  const regression = task === "tabular_regression";
  const objective = regression ? "minimize" : direction;

  const modelVersions = useQuery({
    queryKey: ["model-versions", modelId],
    enabled: ownModel,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/models/{model_id}/versions", {
        params: { path: { model_id: modelId } },
      });
      if (error) throw error;
      return data;
    },
  });
  const modelVersionId = ownModel
    ? (modelVersions.data?.find((v) => v.id === modelVersionChoice) ?? modelVersions.data?.[0])?.id
    : undefined;
  const nothingToTrain = !ownModel && !builtinAllowed;

  const create = useMutation({
    mutationFn: async (form: FormData) => {
      const { error } = await api.POST("/api/v1/projects/{project_id}/hpo-studies", {
        params: { path: { project_id: projectId } },
        body: {
          name: String(form.get("name")),
          dataset_version_id: versionId,
          direction: objective,
          model_version_id: modelVersionId ?? null,
          search_space: searchSpace(space, ownModel),
          algorithm: String(form.get("algorithm")) as "tpe" | "random" | "grid",
          pruner: String(form.get("pruner")) as "none" | "median" | "asha",
          max_trials: Number(form.get("max_trials")),
          max_trial_seconds: Number(form.get("max_trial_seconds")) || null,
          // Absent for the built-in network, whose field is not shown.
          max_trial_memory_mb: Number(form.get("max_trial_memory_mb")) || null,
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
    onError: (e) => setError(e instanceof Error ? e.message : errorMessage(e)),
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
        <Input
          name="name"
          aria-label="Sweep name"
          placeholder="Sweep name, e.g. lr-search"
          required
          autoFocus
        />
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <label className={FIELD}>
            Dataset
            <select
              className={SELECT}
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
          </label>
          <label className={FIELD}>
            Dataset version
            <select
              className={SELECT}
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
          </label>
          <label className={FIELD}>
            Model
            <select
              className={SELECT}
              value={modelId}
              disabled={models.isLoading}
              onChange={(e) => {
                setModelChoice(e.target.value);
                setModelVersionChoice("");
              }}
            >
              {compatible.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
              <option value="" disabled={!builtinAllowed}>
                Built-in test network
              </option>
            </select>
          </label>
          {ownModel && (
            <label className={FIELD}>
              Model version
              <select
                className={SELECT}
                value={modelVersionId ?? ""}
                onChange={(e) => setModelVersionChoice(e.target.value)}
              >
                {modelVersions.data?.map((v) => (
                  <option key={v.id} value={v.id}>
                    v{v.version}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
        <p className="text-xs text-fg-muted">
          {nothingToTrain
            ? `No model fits this ${modality} dataset. Create one on the Models page.`
            : ownModel
              ? "Each trial is a real training run of your model, so sweeps take longer: about 10 seconds of start-up per trial, plus training."
              : "A small stand-in network. Its result does not describe your model."}
        </p>
        {ownModel && modelVersions.data?.length === 0 && (
          <ErrorText>That model has no version yet.</ErrorText>
        )}
        {[models.error, datasets.error, versions.error, modelVersions.error].map(
          (failed, i) => failed && <ErrorText key={i}>{errorMessage(failed)}</ErrorText>,
        )}
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <label className={FIELD}>
            Objective
            <select
              className={SELECT}
              value={objective}
              onChange={(e) => setDirection(e.target.value as "maximize" | "minimize")}
            >
              {!regression && (
                <option value="maximize">
                  Highest validation {task === "seq2seq" ? "token accuracy" : "accuracy"}
                </option>
              )}
              <option value="minimize">Lowest validation loss</option>
            </select>
          </label>
          <label className={FIELD}>
            Search method
            <select name="algorithm" defaultValue="tpe" className={SELECT}>
              <option value="tpe">TPE</option>
              <option value="random">Random</option>
              <option value="grid">Grid</option>
            </select>
          </label>
          <label className={FIELD}>
            Early stopping of trials
            <select
              name="pruner"
              defaultValue="none"
              title="Stop a trial early when its per-epoch score on the objective is clearly behind the others"
              className={SELECT}
            >
              <option value="none">No pruning</option>
              <option value="median">Median pruning</option>
              <option value="asha">ASHA pruning</option>
            </select>
          </label>
          <label className={FIELD}>
            Number of trials
            <Input name="max_trials" type="number" min={1} max={100} defaultValue={10} />
          </label>
          <label className={FIELD}>
            Label column
            <Input name="label_column" placeholder="label" defaultValue="label" />
          </label>
          <label className={FIELD}>
            Time limit per trial (seconds)
            <Input name="max_trial_seconds" type="number" min={1} max={604800} placeholder="none" />
          </label>
          {ownModel && (
            <label className={FIELD}>
              Memory limit per trial (MB of RAM)
              <Input name="max_trial_memory_mb" type="number" min={16} placeholder="none" />
            </label>
          )}
        </div>
        <p className="text-xs text-fg-muted">
          A trial over a limit is stopped and cannot be the best.
          {ownModel &&
            " Memory is main memory, not GPU memory, and includes Python and PyTorch (a few hundred MB)."}
        </p>
        <SearchSpaceFields space={space} ownModel={ownModel} onChange={setSpace} />
        <div className="flex gap-2">
          <Button
            type="submit"
            disabled={
              create.isPending ||
              models.isLoading ||
              !!models.error ||
              nothingToTrain ||
              (ownModel && !modelVersionId)
            }
          >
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

function SearchSpaceFields({
  space,
  ownModel,
  onChange,
}: {
  space: Space;
  ownModel: boolean;
  onChange: (space: Space) => void;
}) {
  const set = (key: keyof Space, patch: object) =>
    onChange({ ...space, [key]: { ...space[key], ...patch } });
  const toggle = (key: keyof Space, label: string) => (
    <label className="flex w-32 items-center gap-2 text-sm text-fg-secondary">
      <input
        type="checkbox"
        className="accent-primary"
        checked={space[key].on}
        onChange={(e) => set(key, { on: e.target.checked })}
      />
      {label}
    </label>
  );

  return (
    <fieldset className="flex flex-col gap-2">
      <legend className="mb-1 text-xs text-fg-muted">Settings to search</legend>
      {RANGES.map(({ key, label, min, max, step }) => (
        <div key={key} className="flex flex-wrap items-center gap-2">
          {toggle(key, label)}
          <div className="flex gap-2">
            {(["low", "high"] as const).map((bound) => (
              <div key={bound} className="w-28">
                <Input
                  type="number"
                  min={min}
                  max={max}
                  step={step}
                  required
                  disabled={!space[key].on}
                  aria-label={`${label} ${bound === "low" ? "from" : "to"}`}
                  className="py-1.5 disabled:opacity-50"
                  value={space[key][bound]}
                  onChange={(e) => set(key, { [bound]: e.target.value })}
                />
              </div>
            ))}
          </div>
        </div>
      ))}
      {CHOICES.filter((c) => !(ownModel && c.key === "hidden_dim")).map(({ key, label }) => (
        <div key={key} className="flex flex-wrap items-center gap-2">
          {toggle(key, label)}
          <div className="w-48">
            <Input
              required
              disabled={!space[key].on}
              aria-label={`${label} choices`}
              title="Whole numbers from 1 to 4096, separated by commas"
              className="py-1.5 disabled:opacity-50"
              value={space[key].choices}
              onChange={(e) => set(key, { choices: e.target.value })}
            />
          </div>
        </div>
      ))}
    </fieldset>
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

  // Above the list, which may still hold what was loaded before the failure.
  const failure = studies.error && <ErrorText>{errorMessage(studies.error)}</ErrorText>;

  if (studies.data?.length === 0) {
    return (
      <Card className="p-6 text-center text-sm text-fg-secondary">
        No sweeps yet. Launch one to search for a better configuration.
      </Card>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {failure}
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
  model_version_id?: string | null;
  job_id?: string | null;
};

/** The API has no cancelled status: a cancelled sweep ends completed (it has a
 * best trial) or failed, and only its summary's opening words say which. */
const isCancelled = (study: Study) =>
  (study.status === "completed" || study.status === "failed") &&
  !!study.summary_md?.startsWith("Sweep cancelled");

const METRIC_LABELS: Record<string, string> = {
  val_loss: "validation loss",
  val_accuracy: "validation accuracy",
  val_miou: "validation mIoU",
  val_map50: "validation mAP@0.5",
  val_token_accuracy: "validation token accuracy",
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
  // A sweep in progress opens itself, so its trials show up as they finish.
  const [expanded, setExpanded] = useState(
    study.status === "running" || study.status === "queued",
  );
  const direction = String(study.objective.direction ?? "maximize");
  const pruner = String(study.objective.pruner ?? "none");
  // Older "minimize" sweeps really did minimize accuracy, and say so in `metric`.
  const stored = String(
    study.objective.metric ?? (direction === "minimize" ? "val_loss" : "val_accuracy"),
  );
  const metric = METRIC_LABELS[stored] ?? "validation accuracy";
  const cancelled = isCancelled(study);
  const failed = study.status === "failed" && !cancelled;

  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
      <Card className="p-4">
        <button
          className="flex w-full flex-wrap items-center justify-between gap-2 text-left"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="min-w-0 break-words font-medium text-fg">{study.name}</span>
            <Badge tone={cancelled ? "default" : (STUDY_TONE[study.status] ?? "default")}>
              {cancelled ? "cancelled" : study.status}
            </Badge>
            <span className="text-xs text-fg-muted">
              {study.algorithm} · {study.max_trials} trials ·{" "}
              {direction === "minimize" ? "lowest" : "highest"} {metric}
              {pruner !== "none" && ` · ${pruner} pruning`}
              {!!study.objective.max_trial_seconds &&
                ` · up to ${String(study.objective.max_trial_seconds)} s per trial`}
              {!!study.objective.max_trial_memory_mb &&
                ` · up to ${String(study.objective.max_trial_memory_mb)} MB per trial`}
            </span>
          </div>
          {study.best_value != null && (
            <span className="font-mono text-sm text-accent">
              {study.best_value.toFixed(4)}
            </span>
          )}
        </button>

        <TunedModel projectId={projectId} versionId={study.model_version_id} />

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

        {(study.status === "queued" || study.status === "running") && study.job_id && (
          <CancelAction
            jobId={study.job_id}
            studyName={study.name}
            projectId={projectId}
            onAnnounce={onAnnounce}
          />
        )}

        {study.status === "failed" && (
          <RetryAction
            studyId={study.id}
            studyName={study.name}
            projectId={projectId}
            onAnnounce={onAnnounce}
          />
        )}

        {study.status === "completed" && study.best_params && (
          <PromoteAction
            studyId={study.id}
            studyName={study.name}
            ownModel={!!study.model_version_id}
            projectId={projectId}
            onAnnounce={onAnnounce}
          />
        )}

        {study.summary_md && failed && (
          <p className="mt-3 rounded-lg border border-danger/30 bg-danger/5 p-3 text-sm text-fg-secondary [overflow-wrap:anywhere]">
            {study.summary_md}
          </p>
        )}
        {study.summary_md && !failed && (
          <div
            className="markdown-body mt-3 overflow-x-auto break-words rounded-lg border border-primary/20 bg-primary/5 p-3 text-sm"
          >
            <ReactMarkdown>{study.summary_md}</ReactMarkdown>
          </div>
        )}

        {expanded && (
          <TrialsTable
            studyId={study.id}
            direction={direction}
            live={study.status === "running" || study.status === "queued"}
          />
        )}
      </Card>
    </motion.div>
  );
}

function TunedModel({ projectId, versionId }: { projectId: string; versionId?: string | null }) {
  const models = useModels(projectId);
  const version = useQuery({
    queryKey: ["model-version", versionId],
    enabled: !!versionId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/model-versions/{version_id}", {
        params: { path: { version_id: versionId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  const name = models.data?.find((m) => m.id === version.data?.ml_model_id)?.name;

  return (
    <p className="mt-1 break-words text-xs text-fg-secondary">
      Tuned:{" "}
      {!versionId
        ? "built-in test network (not your model)"
        : name
          ? `${name} v${version.data?.version}`
          : "your model"}
    </p>
  );
}

function CancelAction({
  jobId,
  studyName,
  projectId,
  onAnnounce,
}: {
  jobId: string;
  studyName: string;
  projectId: string;
  onAnnounce: (message: string) => void;
}) {
  const queryClient = useQueryClient();
  // Set on click, not from the mutation, which reports "pending" a tick later.
  // Stays set: a running sweep stops only between trials' polls.
  const [asked, setAsked] = useState(false);
  const refresh = () =>
    void queryClient.invalidateQueries({ queryKey: ["hpo-studies", projectId] });

  const cancel = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/jobs/{job_id}/cancel", {
        params: { path: { job_id: jobId } },
      });
      // A conflict means it had already finished: nothing to report.
      const code = (error as { error?: { code?: string } } | undefined)?.error?.code;
      if (code === "resource.conflict") return false;
      if (error) throw error;
      return true;
    },
    onSuccess: (accepted) => {
      if (accepted) onAnnounce(`Cancelling ${studyName}.`);
      refresh();
    },
    onError: () => setAsked(false),
  });

  return (
    <div className="mt-2">
      <Button
        variant="danger"
        aria-label={`${asked ? "Cancelling" : "Cancel"} sweep ${studyName}`}
        disabled={asked}
        onClick={() => {
          setAsked(true);
          cancel.mutate();
        }}
      >
        {asked ? "Cancelling…" : "Cancel sweep"}
      </Button>
      {cancel.error && (
        <ErrorText>
          {cancel.error instanceof Error ? cancel.error.message : errorMessage(cancel.error)}
        </ErrorText>
      )}
    </div>
  );
}

function RetryAction({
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
  const queryClient = useQueryClient();
  // Set on click, not from the mutation, which reports "pending" a tick later.
  const [asked, setAsked] = useState(false);
  const retry = useMutation({
    mutationFn: async () => {
      const { error } = await api.POST("/api/v1/hpo-studies/{study_id}/retry", {
        params: { path: { study_id: studyId } },
      });
      if (error) throw error;
    },
    onSuccess: () => {
      onAnnounce(`Retrying ${studyName}.`);
      // The card stays mounted: ready for another failure.
      setAsked(false);
      void queryClient.invalidateQueries({ queryKey: ["hpo-studies", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["hpo-trials", studyId] });
    },
    onError: () => setAsked(false),
  });

  return (
    <div className="mt-2">
      <Button
        variant="ghost"
        aria-label={`Retry sweep ${studyName}`}
        title="Keeps the finished trials and runs the rest"
        disabled={asked}
        onClick={() => {
          setAsked(true);
          retry.mutate();
        }}
      >
        {asked ? "Retrying…" : "Retry sweep"}
      </Button>
      {retry.error && <ErrorText>{errorMessage(retry.error)}</ErrorText>}
    </div>
  );
}

function PromoteAction({
  studyId,
  studyName,
  ownModel,
  projectId,
  onAnnounce,
}: {
  studyId: string;
  studyName: string;
  /** The sweep trained a model version, which promotion reuses. */
  ownModel: boolean;
  projectId: string;
  onAnnounce: (message: string) => void;
}) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [modelId, setModelId] = useState("");

  const models = useModels(projectId);

  // The built-in network only classifies; the server refuses a regression model.
  const trainable = models.data?.filter((m) => ownModel || m.task !== "tabular_regression");
  const chosenModel = modelId || trainable?.[0]?.id || "";

  const versions = useQuery({
    queryKey: ["model-versions", chosenModel],
    enabled: open && !!chosenModel,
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
      if (!ownModel && !version) throw new Error("That model has no version yet.");
      const { data, error } = await api.POST("/api/v1/hpo-studies/{study_id}/promote", {
        params: { path: { study_id: studyId } },
        // With its own model the server needs no choice from us.
        body: ownModel ? {} : { model_version_id: version!.id },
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

  // Both paths show the server's refusal (or ours) as it is.
  const failure = promote.error && (
    <ErrorText>
      {promote.error instanceof Error ? promote.error.message : errorMessage(promote.error)}
    </ErrorText>
  );

  if (ownModel || !open) {
    return (
      <div className="mt-2">
        <Button
          variant="ghost"
          disabled={promote.isPending}
          onClick={() => (ownModel ? promote.mutate() : setOpen(true))}
        >
          {promote.isPending ? "Launching…" : "Promote to run"}
        </Button>
        {failure}
      </div>
    );
  }

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2">
      <select
        aria-label="Model to train"
        value={chosenModel}
        onChange={(e) => setModelId(e.target.value)}
        className="rounded-lg border border-white/10 bg-elevated px-3 py-1.5 text-sm text-fg"
      >
        {trainable?.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name}
          </option>
        ))}
        {trainable?.length === 0 && (
          <option value="">no classification model in this project yet</option>
        )}
      </select>
      {[models.error, versions.error].map(
        (failed, i) => failed && <ErrorText key={i}>{errorMessage(failed)}</ErrorText>,
      )}
      <Button
        onClick={() => promote.mutate()}
        disabled={promote.isPending || !chosenModel}
      >
        {promote.isPending ? "Launching…" : "Launch run"}
      </Button>
      <Button variant="ghost" onClick={() => setOpen(false)}>
        Cancel
      </Button>
      {failure}
    </div>
  );
}

function TrialsTable({
  studyId,
  direction,
  live,
}: {
  studyId: string;
  direction: string;
  live: boolean;
}) {
  const trials = useQuery({
    queryKey: ["hpo-trials", studyId],
    // Socket events refresh this; polling covers a dropped socket.
    refetchInterval: live ? 3000 : false,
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
            t.value == null || t.state !== "complete"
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
      {trials.error && <ErrorText>{errorMessage(trials.error)}</ErrorText>}
      {trials.data && (
        <div className="mb-4 overflow-x-auto">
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
            <Fragment key={t.number}>
            <tr className="border-t border-white/5">
              <td className="py-1 pr-3 font-mono text-fg-secondary">{t.number}</td>
              <td className="py-1 pr-3 font-mono text-fg-secondary">
                {Object.entries(t.params)
                  .map(([k, v]) => `${k}=${typeof v === "number" ? formatAxisValue(v) : v}`)
                  .join(" ")}
              </td>
              <td
                className={`py-1 pr-3 font-mono ${
                  t.state === "complete" && t.value === best ? "text-accent" : "text-fg-secondary"
                }`}
              >
                {t.value != null ? t.value.toFixed(4) : "—"}
              </td>
              <td className={`py-1 ${t.state === "failed" ? "text-danger" : "text-fg-muted"}`}>
                {t.state}
              </td>
            </tr>
            {t.reason && (
              <tr>
                <td
                  colSpan={4}
                  className={`pb-1.5 [overflow-wrap:anywhere] ${
                    t.state === "failed" ? "text-danger" : "text-fg-muted"
                  }`}
                >
                  {t.reason}
                </td>
              </tr>
            )}
            </Fragment>
          ))}
          {trials.data?.length === 0 && (
            <tr>
              <td colSpan={4} className="py-3 text-center text-fg-muted">
                No trials yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
      </div>
    </div>
  );
}
