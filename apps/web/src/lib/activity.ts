/** Human-readable activity feed (FR-16.3). Sentences are built from the event
 * name and payload emitted by studio_api; unknown events fall back to the raw
 * name so new backend events still show up. */

export type ActivityTone = "default" | "success" | "warning" | "danger";

export type ActivityLike = {
  actor_type: string;
  actor_id: string | null;
  event: string;
  payload: Record<string, unknown>;
};

const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);
const words = (v: string) => v.replaceAll("_", " ");
const quoted = (v: string | null) => (v ? `“${v}”` : "");

export function describeEvent(
  event: string,
  payload: Record<string, unknown>,
  ctx: { memberName?: (userId: string) => string | undefined; actorId?: string | null } = {},
): string {
  const p = payload ?? {};
  switch (event) {
    case "project.created":
      return "created the project";
    case "project.updated": {
      const parts: string[] = [];
      if (str(p.name)) parts.push(`renamed the project to ${quoted(str(p.name))}`);
      if (p.archived === true) parts.push("archived the project");
      if (p.archived === false) parts.push("unarchived the project");
      if (p.description) parts.push("updated the description");
      return parts.length ? parts.join(" and ") : "updated the project";
    }
    case "project.settings_changed": {
      const parts: string[] = [];
      if (typeof p.auto_approve_agent === "boolean") {
        parts.push(`turned auto-approve ${p.auto_approve_agent ? "on" : "off"}`);
      }
      if (typeof p.require_prod_approval === "boolean") {
        parts.push(`turned production approval ${p.require_prod_approval ? "on" : "off"}`);
      }
      return parts.length ? parts.join(" and ") : "changed project settings";
    }
    case "member.added": {
      const userId = str(p.user_id);
      const role = str(p.role);
      const asRole = role ? ` as ${role}` : "";
      // Accepting an invitation records the joiner as the actor, so the feed
      // already names them; only name the member when someone else added them.
      if (userId && userId === ctx.actorId) return `joined the project${asRole}`;
      const who = userId ? ctx.memberName?.(userId) : undefined;
      return `added ${who ?? "a member"}${asRole}`;
    }
    case "dataset.created":
      return `created dataset ${quoted(str(p.name))}`.trim();
    case "dataset.version_created":
      return `created dataset version v${p.version ?? "?"}${p.splits ? " with a train/val/test split" : ""}`;
    case "dataset.version_status": {
      const status = str(p.status);
      const findings = typeof p.findings === "number" ? ` (${p.findings} findings)` : "";
      return `dataset ${status ? words(status) : "updated"}${findings}`;
    }
    case "model.created":
      return `created model ${quoted(str(p.name))}`.trim();
    case "model.version_created":
      return `saved model v${p.version ?? "?"}${p.has_ir === false ? " (custom code)" : ""}`;
    case "run.created":
      return p.reproduced_from
        ? `reproduced run ${quoted(str(p.name))}`.trim()
        : `started run ${quoted(str(p.name))}`.trim();
    case "registry.version_created":
      return `registered model version v${p.version ?? "?"}`;
    case "registry.stage_changed":
      return `moved v${p.version ?? "?"} to ${str(p.stage) ?? "a new stage"}`;
    case "registry.promotion_requested":
      return `requested production promotion for v${p.version ?? "?"}`;
    case "registry.promotion_rejected":
      return `rejected the promotion request for v${p.version ?? "?"}`;
    case "deployment.created":
      return `created endpoint ${str(p.slug) ?? ""}`.trim();
    case "deployment.status_changed": {
      const status = str(p.status);
      if (status === "healthy") return "endpoint is healthy";
      if (status === "build_failed") return "endpoint build failed";
      if (status === "rolled_back") return "rolled back an endpoint";
      return `endpoint ${status ? words(status) : "changed"}`;
    }
    case "deployment.drift":
      return `drift check: ${str(p.severity) ?? "done"}`;
    case "document.generated":
      return `generated a ${str(p.kind) ? words(String(p.kind)) : "document"}`;
    case "hpo.completed":
      return typeof p.best_value === "number"
        ? `finished a tuning study (best ${Number(p.best_value.toPrecision(4))})`
        : "finished a tuning study";
    case "comment.created":
      return `commented on a ${str(p.target_type) ? words(String(p.target_type)) : "thread"}`;
    case "job.status_changed":
      return `${str(p.kind) ?? "job"} ${str(p.status) ?? "changed"}`;
    default:
      return event;
  }
}

export function activityTone(event: string, payload: Record<string, unknown>): ActivityTone {
  const p = payload ?? {};
  if (event === "job.status_changed") {
    if (p.status === "failed") return "danger";
    if (p.status === "succeeded") return "success";
  }
  if (event === "deployment.status_changed") {
    if (p.status === "build_failed") return "danger";
    if (p.status === "healthy") return "success";
  }
  if (event === "deployment.drift") {
    if (p.severity === "critical") return "danger";
    if (p.severity === "warning") return "warning";
  }
  if (event === "registry.promotion_requested") return "warning";
  return "default";
}

export function actorLabel(
  item: Pick<ActivityLike, "actor_type" | "actor_id">,
  memberName: (userId: string) => string | undefined,
): string {
  if (item.actor_type === "agent") return "AI";
  if (item.actor_type === "system") return "System";
  return (item.actor_id ? memberName(item.actor_id) : undefined) ?? "Someone";
}

export function relativeTime(iso: string, now: number = Date.now()): string {
  const then = Date.parse(iso);
  if (Number.isNaN(then)) return "";
  const s = Math.max(0, Math.round((now - then) / 1000));
  if (s < 45) return "just now";
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.round(h / 24);
  if (d < 7) return `${d}d ago`;
  return new Date(then).toLocaleDateString("en-US", { month: "short", day: "numeric" });
}
