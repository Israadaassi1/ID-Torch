/** Helpers for the AI plan approval flow (FR-2.3). */

/** Parse the text of a step's arguments editor. The API requires a JSON
 * object, so arrays, scalars and null are rejected with a clear message. */
export function parseToolArgs(
  text: string,
): { ok: true; value: Record<string, unknown> } | { ok: false; message: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (e) {
    return { ok: false, message: `Not valid JSON: ${e instanceof SyntaxError ? e.message : "parse error"}` };
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { ok: false, message: "Arguments must be a JSON object, e.g. {\"epochs\": 5}." };
  }
  return { ok: true, value: parsed as Record<string, unknown> };
}

/** One-line preview of args for a collapsed step, capped so long payloads
 * (e.g. generated code) don't blow up the card. */
export function argsPreview(args: Record<string, unknown>, max = 80): string {
  const text = JSON.stringify(args);
  if (text === "{}") return "no arguments";
  return text.length <= max ? text : `${text.slice(0, max - 1)}…`;
}

const KEY_PREFIX = "studio-pending-plan:";

/** A plan waiting on approval must outlive a page reload — the server has no
 * "list pending plans" endpoint, so the id is remembered per conversation. */
export function loadPendingPlan(conversationId: string): string | null {
  try {
    return sessionStorage.getItem(KEY_PREFIX + conversationId);
  } catch {
    return null;
  }
}

export function savePendingPlan(conversationId: string, planId: string | null): void {
  try {
    if (planId === null) sessionStorage.removeItem(KEY_PREFIX + conversationId);
    else sessionStorage.setItem(KEY_PREFIX + conversationId, planId);
  } catch {
    // Storage can be unavailable (private mode); the plan just won't survive a reload.
  }
}
