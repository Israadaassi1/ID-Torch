/** Summary of open (unacknowledged) alerts for the navigation badge (FR-14.4). */

export type AlertBadge = {
  count: number;
  /** Compact text for the badge; capped so it never widens the rail icon. */
  label: string;
  tone: "danger" | "warning" | "info";
  /** For screen readers and the tooltip. */
  description: string;
};

export function summarizeAlerts(alerts: readonly { severity: string }[]): AlertBadge | null {
  const count = alerts.length;
  if (count === 0) return null;
  const critical = alerts.filter((a) => a.severity === "critical").length;
  const tone = critical > 0 ? "danger" : alerts.some((a) => a.severity === "warning") ? "warning" : "info";
  const noun = count === 1 ? "alert" : "alerts";
  return {
    count,
    label: count > 9 ? "9+" : String(count),
    tone,
    description: critical > 0 ? `${count} open ${noun}, ${critical} critical` : `${count} open ${noun}`,
  };
}
