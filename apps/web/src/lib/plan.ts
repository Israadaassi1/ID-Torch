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

/** The plan a conversation's card shows. This tab's own plan wins while it
 * belongs to the open conversation — it must stay on screen after approval
 * to show step results, when it is no longer pending. Otherwise the newest
 * plan the server says is awaiting approval, which is what makes a plan
 * survive a reload, another tab, or a teammate's turn (it used to live in
 * sessionStorage, which lost it with the tab and showed it to no one else). */
export function planToShow(
  active: { conversationId: string; planId: string } | null,
  conversationId: string | null,
  pendingPlanIds: string[] | undefined,
): string | null {
  if (!conversationId) return null;
  if (active && active.conversationId === conversationId) return active.planId;
  return pendingPlanIds?.[0] ?? null;
}
