"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { Button, Card, ErrorText, Input } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import {
  SPLIT_PRESETS,
  SPLIT_STRATEGIES,
  approxCounts,
  percentsFromSplits,
  splitProblem,
  strategyFromSplits,
  toFractions,
  type SplitPercents,
  type SplitStrategy,
} from "@/lib/splits";

const PARTS = [
  { key: "train", label: "Train", bar: "bg-primary/70" },
  { key: "val", label: "Validation", bar: "bg-accent/70" },
  { key: "test", label: "Test", bar: "bg-success/70" },
] as const;

/** Named, deterministic train/val/test split for a ready dataset version
 * (FR-3.6). Splitting creates a new immutable version over the same data. */
export function SplitsCard({
  datasetId,
  versionId,
  numSamples,
  splits,
  stratify,
  onCreated,
}: {
  datasetId: string;
  versionId: string;
  numSamples: number | null;
  splits: Record<string, unknown> | null;
  /** Whether this version's classes are known, so stratifying is possible at
   *  all. Resolved by the page, which holds the analysis summary. */
  stratify: { available: boolean; reason: string | null };
  onCreated: (versionId: string) => void;
}) {
  const queryClient = useQueryClient();
  const existing = percentsFromSplits(splits);
  const [percents, setPercents] = useState<SplitPercents>(
    existing?.percents ?? SPLIT_PRESETS[0].percents,
  );
  const [seed, setSeed] = useState(existing?.seed ?? 42);
  const [strategy, setStrategy] = useState<SplitStrategy>(strategyFromSplits(splits));
  const [error, setError] = useState<string | null>(null);

  const problem = splitProblem(percents);
  const counts = numSamples != null ? approxCounts(numSamples, percents) : null;

  const create = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/dataset-versions/{version_id}/splits", {
        params: { path: { version_id: versionId } },
        body: { ...toFractions(percents), seed, strategy },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (version) => {
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["versions", datasetId] });
      onCreated(version.id);
    },
    onError: (e) => setError(errorMessage(e)),
  });

  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-medium text-fg-secondary">Train / validation / test split</h3>
        {existing ? (
          <span className="text-xs text-fg-muted">
            saved on this version{existing.seed != null && ` · seed ${existing.seed}`}
          </span>
        ) : (
          <span className="text-xs text-fg-muted">not split yet</span>
        )}
      </div>

      <div
        className="mb-3 flex h-2.5 overflow-hidden rounded-full bg-white/8"
        role="img"
        aria-label={`Split ${percents.train}/${percents.val}/${percents.test}`}
      >
        {PARTS.map((p) => (
          <div
            key={p.key}
            className={p.bar}
            style={{ width: `${Math.max(0, percents[p.key])}%` }}
          />
        ))}
      </div>

      <div className="grid grid-cols-3 gap-3">
        {PARTS.map((p) => (
          <label key={p.key} className="flex flex-col gap-1 text-xs text-fg-muted">
            {p.label} %
            <Input
              type="number"
              min={1}
              max={98}
              value={Number.isNaN(percents[p.key]) ? "" : percents[p.key]}
              onChange={(e) => setPercents({ ...percents, [p.key]: e.target.valueAsNumber })}
            />
            {counts && (
              <span className="font-mono text-[11px] text-fg-secondary">
                ≈ {counts[p.key].toLocaleString()} rows
              </span>
            )}
          </label>
        ))}
      </div>

      <div className="mt-3 flex flex-wrap items-end gap-3">
        <div className="flex gap-1">
          {SPLIT_PRESETS.map((preset) => (
            <button
              key={preset.label}
              onClick={() => setPercents(preset.percents)}
              className="rounded-md border border-white/10 px-2 py-1 text-xs text-fg-secondary hover:bg-white/5"
            >
              {preset.label}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-xs text-fg-muted">
          Assign
          <select
            className="rounded-md border border-white/10 bg-bg-raised px-2 py-1.5 text-xs text-fg"
            value={strategy}
            onChange={(e) => setStrategy(e.target.value as SplitStrategy)}
          >
            {SPLIT_STRATEGIES.map((option) => (
              <option
                key={option.value}
                value={option.value}
                // Disabled with a reason shown below rather than offered and
                // then rejected by the API with a 422.
                disabled={option.value === "stratified" && !stratify.available}
              >
                {option.label}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2 text-xs text-fg-muted">
          Seed
          <Input
            type="number"
            className="w-24 py-1.5"
            value={Number.isNaN(seed) ? "" : seed}
            onChange={(e) => setSeed(e.target.valueAsNumber)}
          />
        </label>
        <Button
          className="ml-auto"
          disabled={problem !== null || Number.isNaN(seed) || create.isPending}
          onClick={() => create.mutate()}
        >
          {create.isPending ? "Creating…" : "Create split version"}
        </Button>
      </div>
      <p className="mt-2 text-xs text-fg-muted">
        {problem ??
          (!stratify.available && stratify.reason
            ? stratify.reason
            : SPLIT_STRATEGIES.find((o) => o.value === strategy)?.help)}
      </p>
      <ErrorText>{error}</ErrorText>
    </Card>
  );
}
