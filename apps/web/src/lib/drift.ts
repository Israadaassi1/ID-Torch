/** Drift helpers (FR-14.3). Thresholds mirror PSI_WARNING / PSI_CRITICAL in
 * studio_api/monitor/drift.py; the server assigns severity, the UI only uses
 * these to place per-feature markers and colours. */

export const PSI_WARNING = 0.1;
export const PSI_CRITICAL = 0.25;
/** The drift job needs this many logged predictions before it writes a report. */
export const MIN_RECENT_PREDICTIONS = 20;

export type FeatureDrift = { name: string; psi: number; ksSignificant: boolean };

export function psiLevel(psi: number): "ok" | "warning" | "critical" {
  if (psi >= PSI_CRITICAL) return "critical";
  if (psi >= PSI_WARNING) return "warning";
  return "ok";
}

/** Per-feature PSI from a report's loosely-typed `input_drift`, worst first,
 * each flagged with whether an independent two-sample KS test also found it
 * significant (p < 0.05, per `ks_significant_features` — a second signal
 * alongside PSI, since PSI's binning choice can mask or manufacture shifts
 * that a binning-free test wouldn't). Non-numeric entries are dropped rather
 * than rendered as NaN. */
export function featureDrift(inputDrift: Record<string, unknown> | null | undefined): {
  max: number;
  features: FeatureDrift[];
} {
  const raw = inputDrift?.per_feature_psi;
  const significant = inputDrift?.ks_significant_features;
  const significantNames = new Set(Array.isArray(significant) ? significant : []);
  const features =
    raw && typeof raw === "object"
      ? Object.entries(raw as Record<string, unknown>)
          .filter((e): e is [string, number] => typeof e[1] === "number" && Number.isFinite(e[1]))
          .map(([name, psi]) => ({ name, psi, ksSignificant: significantNames.has(name) }))
          .sort((a, b) => b.psi - a.psi)
      : [];
  const reported = inputDrift?.max_psi;
  const max =
    typeof reported === "number" && Number.isFinite(reported)
      ? reported
      : (features[0]?.psi ?? 0);
  return { max, features };
}

/** Bar width against a fixed scale that ends at 2× the critical threshold, so
 * a "warning" bar is visibly short of "critical" instead of both looking full. */
export function psiBarPercent(psi: number): number {
  return Math.min(100, Math.max(2, (psi / (PSI_CRITICAL * 2)) * 100));
}

export function windowCounts(window: Record<string, unknown> | null | undefined): {
  recent: number | null;
  baseline: number | null;
} {
  const n = (v: unknown) => (typeof v === "number" ? v : null);
  return { recent: n(window?.n_recent), baseline: n(window?.n_baseline) };
}
