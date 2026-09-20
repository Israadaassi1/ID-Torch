/** Team-management rules (FR-1.3/1.4). These mirror the server checks in
 * studio_api/projects/service.py so the UI only offers actions that can
 * succeed; the server remains the authority. */

export type Role = "viewer" | "editor" | "admin" | "owner";

/** Roles an actor may grant. The owner role can never be granted, and only
 * the owner may hand out admin. */
export function assignableRoles(actor: Role): Role[] {
  if (actor === "owner") return ["viewer", "editor", "admin"];
  if (actor === "admin") return ["viewer", "editor"];
  return [];
}

/** Whether `actor` may change or remove a member holding `target`. */
export function canManageMember(actor: Role, target: Role): boolean {
  if (target === "owner") return false;
  if (actor === "owner") return true;
  return actor === "admin" && target !== "admin";
}

export function inviteLink(origin: string, token: string): string {
  return `${origin}/invite/${encodeURIComponent(token)}`;
}

/** Only same-origin absolute paths are honoured as a post-login destination;
 * anything else (protocol URLs, `//host`, backslash tricks) falls back to `/`. */
export function safeNextPath(raw: string | null | undefined): string {
  if (!raw || !raw.startsWith("/")) return "/";
  if (raw.startsWith("//") || raw.startsWith("/\\") || /[\r\n]/.test(raw)) return "/";
  return raw;
}

export function loginHref(pathname: string): string {
  return pathname === "/" || pathname === "" ? "/login" : `/login?next=${encodeURIComponent(pathname)}`;
}
