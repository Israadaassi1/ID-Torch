/** Registry stage transitions (FR-12.2/12.3). Only one version per model can be
 * `production`; promoting another demotes the incumbent to `none`, which is what
 * makes rollback "promote the older version" (studio_api.registry.service). */

export type Stage = "none" | "staging" | "production" | "archived";

export type StageVersion = { id: string; version: number; stage: string };

export type StageAction = { stage: Stage; label: string; confirm?: string };

/** The stage changes offered for `version`, given all versions of its model. */
export function stageActions(version: StageVersion, siblings: readonly StageVersion[]): StageAction[] {
  const incumbent = siblings.find((v) => v.stage === "production" && v.id !== version.id);
  const actions: StageAction[] = [];

  if (version.stage !== "production") {
    const rollback = incumbent !== undefined && incumbent.version > version.version;
    actions.push({
      stage: "production",
      label: rollback ? `Roll back production to v${version.version}` : "Promote to production",
      confirm: incumbent
        ? `v${incumbent.version} is in production and will move to "none". Make v${version.version} the production version?`
        : undefined,
    });
  }
  if (version.stage !== "staging") actions.push({ stage: "staging", label: "Move to staging" });
  if (version.stage !== "none") {
    actions.push({
      stage: "none",
      label: "Clear stage",
      confirm:
        version.stage === "production"
          ? `v${version.version} is serving as production. Remove its production label?`
          : undefined,
    });
  }
  if (version.stage !== "archived") {
    actions.push({
      stage: "archived",
      label: "Archive",
      confirm:
        version.stage === "production"
          ? `v${version.version} is the production version. Archive it anyway?`
          : undefined,
    });
  }
  return actions;
}

/** Newest-first lists put the current production version wherever it falls; this
 * finds it regardless of order. */
export function productionVersion<T extends StageVersion>(versions: readonly T[]): T | undefined {
  return versions.find((v) => v.stage === "production");
}

/** R3.6: side-by-side version comparison, built entirely from fields the
 * registry already returns (`signature` — an architecture summary set at
 * registration time, studio_api/registry/service.py's `_infer_signature` —
 * and `metrics`, the registered run's headline metric) — no new endpoint. */
export type ComparableVersion = {
  id: string;
  version: number;
  stage: string;
  created_at: string;
  size_bytes: number | null;
  // The generated API type for both fields is a plain string-keyed record
  // (FastAPI/Pydantic erase dict[str, Any] to that), so values are read
  // defensively below rather than trusted at the type level.
  signature: Record<string, unknown> | null;
  metrics: Record<string, unknown> | null;
};

export type ComparisonRow = {
  label: string;
  /** One cell per compared version, same order as the input list. */
  values: (string | number | null)[];
  /** Only set for metric rows: each value's difference from the first
   * version's value, so a reader doesn't have to do the subtraction. */
  deltas?: (number | null)[];
};

function formatShape(shape: unknown): string | null {
  return Array.isArray(shape) ? `[${shape.join(", ")}]` : null;
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" ? value : null;
}

function stringOrUndefined(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

export function compareVersions(versions: readonly ComparableVersion[]): ComparisonRow[] {
  if (versions.length < 2) return [];

  const rows: ComparisonRow[] = [
    { label: "Version", values: versions.map((v) => `v${v.version}`) },
    { label: "Stage", values: versions.map((v) => v.stage) },
    { label: "Registered", values: versions.map((v) => v.created_at) },
    {
      label: "Parameters",
      values: versions.map((v) => numberOrNull(v.signature?.total_params)),
    },
    {
      label: "Input shape",
      values: versions.map((v) => formatShape(v.signature?.input_shape)),
    },
    {
      label: "Output shape",
      values: versions.map((v) => formatShape(v.signature?.output_shape)),
    },
    { label: "Checkpoint size", values: versions.map((v) => v.size_bytes) },
  ];

  // One row per distinct headline metric name seen across the selected
  // versions — usually one (every version of the same model tends to
  // optimize the same metric), but never assumed.
  const metricNameOf = (v: ComparableVersion) => stringOrUndefined(v.metrics?.name);
  const metricNames = [...new Set(versions.map(metricNameOf).filter((n): n is string => !!n))];
  for (const name of metricNames) {
    const values = versions.map((v) =>
      metricNameOf(v) === name ? numberOrNull(v.metrics?.value) : null,
    );
    const base = values.find((v): v is number => v !== null) ?? null;
    const deltas = values.map((v) => (v === null || base === null ? null : v - base));
    rows.push({ label: name, values, deltas });
  }

  return rows;
}
