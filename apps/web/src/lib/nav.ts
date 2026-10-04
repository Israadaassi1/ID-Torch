/** Project workspace sections, shared by the icon rail and the command palette. */
export const PROJECT_SECTIONS = [
  { label: "Data", icon: "▤", segment: "data", keywords: "datasets upload splits analysis" },
  { label: "Models", icon: "◈", segment: "models", keywords: "architecture layers builder code" },
  { label: "Train", icon: "▲", segment: "train", keywords: "training runs start launch" },
  { label: "Runs", icon: "≣", segment: "experiments", keywords: "experiments compare search" },
  { label: "Tune", icon: "⚙", segment: "tune", keywords: "hyperparameter optimization hpo study" },
  { label: "Deploy", icon: "↗", segment: "deploy", keywords: "registry endpoints serve drift explain" },
  { label: "Docs", icon: "❒", segment: "docs", keywords: "readme model card report" },
] as const;

export const sectionHref = (projectId: string, segment: string): string =>
  `/p/${projectId}/${segment}`;

export const projectIdFromPath = (pathname: string): string | null =>
  pathname.match(/^\/p\/([^/]+)/)?.[1] ?? null;

/** The project section a pathname is currently on (FR-16.6 "viewing what"
 * presence) — the same segment→label mapping the icon rail uses, so what a
 * teammate sees matches the rail's own naming. Null outside a project or on
 * a project's own overview page (no section segment yet). */
export const sectionFromPath = (pathname: string): string | null => {
  const segment = pathname.match(/^\/p\/[^/]+\/([^/]+)/)?.[1];
  if (!segment) return null;
  return PROJECT_SECTIONS.find((s) => s.segment === segment)?.label ?? null;
};
