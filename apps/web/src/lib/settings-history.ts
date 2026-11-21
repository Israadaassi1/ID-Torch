/** Project settings change history (FR-16.3). */

const SETTING_LABELS: Record<string, string> = {
  auto_approve_agent: "Auto-approve agent plans",
  require_prod_approval: "Require approval for production",
  quota_ai_tokens_per_day: "AI token quota/day",
  quota_storage_bytes: "Storage quota",
  quota_training_minutes_per_day: "Training-time quota/day",
};

const QUOTA_KEYS = new Set([
  "quota_ai_tokens_per_day",
  "quota_storage_bytes",
  "quota_training_minutes_per_day",
]);

function formatQuotaValue(key: string, value: number): string {
  if (key === "quota_storage_bytes") {
    const gb = value / 1024 ** 3;
    return gb >= 1 ? `${gb.toFixed(gb >= 10 ? 0 : 1)} GB` : `${Math.round(value / 1024 ** 2)} MB`;
  }
  return value.toLocaleString();
}

/** One readable sentence fragment per changed setting, e.g. "enabled
 * Auto-approve agent plans, set AI token quota/day to 100,000". An
 * unrecognized key (a future setting this UI hasn't learned a label for
 * yet) falls back to its raw name rather than being silently dropped. */
export function describeSettingsChange(
  changes: Record<string, boolean | number | null>,
): string {
  const parts = Object.entries(changes).map(([key, value]) => {
    const label = SETTING_LABELS[key] ?? key;
    if (QUOTA_KEYS.has(key)) {
      return value === null
        ? `cleared ${label} (now unlimited)`
        : `set ${label} to ${formatQuotaValue(key, value as number)}`;
    }
    return `${value ? "enabled" : "disabled"} ${label}`;
  });
  return parts.length > 0 ? parts.join(", ") : "no changes";
}
