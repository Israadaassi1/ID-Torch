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
