/** Links from a finished plan step to the things it created or changed (FR-2.6).
 * The agent tools report them as `result_refs` (studio_api/agent/tools.py). */

import { sectionHref } from "./nav";

export type RefLink = { label: string; href: string };

// Which workspace section owns each kind of entity, and what to call it. Several
// keys can describe the same thing (a model and its new version), so they share
// a label and collapse into one link. `param` marks the ones whose page can open
// a specific record via a query parameter (`?run=<id>`, `?model=<id>`).
const REF_TARGETS: Record<string, { label: string; segment: string; param?: string }> = {
  run_id: { label: "Run", segment: "train", param: "run" },
  model_id: { label: "Model", segment: "models", param: "model" },
  model_version_id: { label: "Model", segment: "models" },
  dataset_version_id: { label: "Dataset version", segment: "data" },
  study_id: { label: "Tuning study", segment: "tune" },
  explanation_id: { label: "Explanation", segment: "deploy" },
  registry_model_id: { label: "Registry entry", segment: "deploy" },
  registry_version_id: { label: "Registry entry", segment: "deploy" },
  deployment_id: { label: "Endpoint", segment: "deploy" },
  document_id: { label: "Document", segment: "docs" },
};

/** One link per distinct entity kind, in the order the tool reported them. A
 * link that opens the exact record wins over a plain section link for the same
 * kind, whichever key came first. Unknown keys and non-string values (e.g. from
 * a newer backend) are ignored. */
export function refLinks(projectId: string, refs: Record<string, unknown> | null | undefined): RefLink[] {
  if (!refs) return [];
  const byLabel = new Map<string, { link: RefLink; deep: boolean }>();
  for (const [key, value] of Object.entries(refs)) {
    const target = REF_TARGETS[key];
    if (!target || typeof value !== "string" || !value) continue;
    const deep = target.param !== undefined;
    const existing = byLabel.get(target.label);
    if (existing && (existing.deep || !deep)) continue;
    const base = sectionHref(projectId, target.segment);
    byLabel.set(target.label, {
      link: { label: target.label, href: deep ? `${base}?${target.param}=${encodeURIComponent(value)}` : base },
      deep,
    });
  }
  return [...byLabel.values()].map((e) => e.link);
}
