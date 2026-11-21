/** Dataset split helpers (FR-3.6). The UI edits whole-number percentages; the
 * API takes fractions in (0, 1) that must sum to exactly 1. */

export type SplitPercents = { train: number; val: number; test: number };

export const SPLIT_PRESETS: { label: string; percents: SplitPercents }[] = [
  { label: "80 / 10 / 10", percents: { train: 80, val: 10, test: 10 } },
  { label: "70 / 15 / 15", percents: { train: 70, val: 15, test: 15 } },
  { label: "60 / 20 / 20", percents: { train: 60, val: 20, test: 20 } },
];

export function percentSum(p: SplitPercents): number {
  return p.train + p.val + p.test;
}

/** Each part must be a whole number in 1..98 and the parts must total 100. */
export function splitProblem(p: SplitPercents): string | null {
  for (const [name, value] of Object.entries(p)) {
    if (!Number.isInteger(value) || value < 1 || value > 98) {
      return `${name} must be a whole number between 1 and 98.`;
    }
  }
  const sum = percentSum(p);
  return sum === 100 ? null : `Percentages must total 100 (now ${sum}).`;
}

export function toFractions(p: SplitPercents) {
  return {
    train: { fraction: p.train / 100 },
    val: { fraction: p.val / 100 },
    test: { fraction: p.test / 100 },
  };
}

/** Approximate row counts per split. The remainder from rounding goes to
 * train so the parts always add up to `total`. */
export function approxCounts(total: number, p: SplitPercents): SplitPercents {
  const val = Math.round((total * p.val) / 100);
  const test = Math.round((total * p.test) / 100);
  return { train: total - val - test, val, test };
}

/** Read the `splits` JSON a version carries back into whole percentages. */
export function percentsFromSplits(
  splits: Record<string, unknown> | null | undefined,
): { percents: SplitPercents; seed: number | null } | null {
  const fractions = splits?.fractions as Record<string, unknown> | undefined;
  if (!fractions) return null;
  const pct = (k: string) => Math.round(Number(fractions[k]) * 100);
  const percents = { train: pct("train"), val: pct("val"), test: pct("test") };
  if (!Object.values(percents).every(Number.isFinite)) return null;
  const seed = typeof splits?.seed === "number" ? splits.seed : null;
  return { percents, seed };
}

/** Split strategies the API accepts (R4.4, FR-3.6). `hash_by_index` buckets
 *  each row by hashing its position; `stratified` preserves every class's
 *  proportions in every split, which needs the label values. */
export type SplitStrategy = "hash_by_index" | "stratified";

export const SPLIT_STRATEGIES: {
  value: SplitStrategy;
  label: string;
  help: string;
}[] = [
  {
    value: "hash_by_index",
    label: "By row position",
    help: "Deterministic: the same seed always yields the same assignment.",
  },
  {
    value: "stratified",
    label: "Stratified by class",
    help:
      "Each class keeps its proportions in every split — so a rare class still " +
      "appears in training instead of landing entirely in one split by chance.",
  },
];

export function strategyFromSplits(
  splits: Record<string, unknown> | null | undefined,
): SplitStrategy {
  // Versions created before the strategy field existed carry no strategy and
  // were all assigned by row position, which is what the API defaults to.
  return splits?.strategy === "stratified" ? "stratified" : "hash_by_index";
}

/** Whether this version can be stratified at all.
 *
 *  Mirrors the server's own gate (`datasets/service._stratification_label`)
 *  so the option is disabled with a reason rather than offered and then
 *  rejected with a 422. The question is "are this version's classes known":
 *  a continuous target has none to balance, and the tabular profiler records
 *  `class_counts` only for a label column with a bounded set of values. */
export function stratifyAvailability(
  summary: Record<string, unknown> | null | undefined,
  schemaInfo: Record<string, unknown> | null | undefined,
): { available: boolean; reason: string | null } {
  const hasClasses = (value: unknown) =>
    typeof value === "object" && value !== null && Object.keys(value).length > 0;

  if (hasClasses(summary?.class_counts) && typeof summary?.label_column === "string") {
    return { available: true, reason: null };
  }
  if (hasClasses(schemaInfo?.class_counts)) {
    return { available: true, reason: null };
  }
  return {
    available: false,
    reason:
      "Stratifying needs a label column with a known set of classes, and none " +
      "was recorded for this version.",
  };
}
