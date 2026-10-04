/** Project settings change history (FR-16.3). */

const SETTING_LABELS: Record<string, string> = {
  auto_approve_agent: "Auto-approve agent plans",
  require_prod_approval: "Require approval for production",
};

/** One readable sentence fragment per changed toggle, e.g. "enabled
 * Auto-approve agent plans, disabled Require approval for production". An
 * unrecognized key (a future setting this UI hasn't learned a label for
 * yet) falls back to its raw name rather than being silently dropped. */
export function describeSettingsChange(changes: Record<string, boolean>): string {
  const parts = Object.entries(changes).map(
    ([key, value]) => `${value ? "enabled" : "disabled"} ${SETTING_LABELS[key] ?? key}`,
  );
  return parts.length > 0 ? parts.join(", ") : "no changes";
}
