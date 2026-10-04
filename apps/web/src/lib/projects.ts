/** Project lifecycle helpers (FR-1.4). Permissions mirror the server: PATCH
 * needs admin, DELETE needs owner. The server stays the authority. */
import type { Role } from "./team";

export const canEditProject = (role: Role): boolean => role === "admin" || role === "owner";
export const canDeleteProject = (role: Role): boolean => role === "owner";

/** Deletion requires typing the exact project name (case-sensitive, like the API). */
export const confirmMatches = (typed: string, projectName: string): boolean =>
  typed === projectName;

export function splitProjects<T extends { archived_at: string | null }>(
  projects: readonly T[],
): { active: T[]; archived: T[] } {
  return {
    active: projects.filter((p) => !p.archived_at),
    archived: projects.filter((p) => p.archived_at),
  };
}

export type ProjectDraft = { name: string; description: string };

/** Only the fields that changed, so an unchanged Save sends nothing. `null`
 * means the draft is invalid (blank name) — the caller disables Save. */
export function projectChanges(
  current: { name: string; description: string | null },
  draft: ProjectDraft,
): { name?: string; description?: string } | null {
  const name = draft.name.trim();
  if (!name) return null;
  const changes: { name?: string; description?: string } = {};
  if (name !== current.name) changes.name = name;
  if (draft.description !== (current.description ?? "")) changes.description = draft.description;
  return changes;
}
