/** Turn the analysis `summary` JSON (studio_api/datasets/profilers.py) into
 * display rows. The payload is loosely typed and differs per modality, so
 * everything here tolerates missing or malformed fields. */

export type Fact = { label: string; value: string; warn?: boolean };
export type ColumnStats = {
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
};

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Whole numbers grouped; fractions to 3 significant decimals; extremes in
 * exponent form so a 1e-7 std doesn't render as "0". Null becomes an em dash. */
export function formatStat(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  if (Number.isInteger(n) && Math.abs(n) < 1e9) return n.toLocaleString("en-US");
  const abs = Math.abs(n);
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-3)) return n.toExponential(2);
  return Number(n.toPrecision(4)).toLocaleString("en-US", { maximumFractionDigits: 4 });
}

function range(dist: unknown): string | null {
  if (!dist || typeof dist !== "object") return null;
  const d = dist as Record<string, unknown>;
  const [min, max, mean] = [num(d.min), num(d.max), num(d.mean)];
  if (min === null || max === null) return null;
  return `${formatStat(min)}–${formatStat(max)}${mean === null ? "" : ` (avg ${formatStat(mean)})`}`;
}

export function summaryFacts(summary: Record<string, unknown> | null | undefined): Fact[] {
  if (!summary) return [];
  const facts: Fact[] = [];
  const count = (label: string, v: unknown, warnIfPositive = false) => {
    const n = num(v);
    if (n !== null) facts.push({ label, value: formatStat(n), warn: warnIfPositive && n > 0 });
  };

  if (num(summary.num_rows) !== null) {
    count("Rows", summary.num_rows);
    count("Columns", summary.num_columns);
    count("Duplicate rows", summary.duplicate_rows, true);
    if (typeof summary.label_column === "string") {
      facts.push({ label: "Label column", value: summary.label_column });
    }
    const classes = summary.class_counts;
    if (classes && typeof classes === "object") {
      facts.push({ label: "Classes", value: formatStat(Object.keys(classes).length) });
    }
  } else if (num(summary.profiled_images) !== null) {
    count("Images profiled", summary.profiled_images);
    count("Corrupted", summary.corrupted, true);
    count("Duplicate groups", summary.duplicate_groups, true);
    const w = range(summary.width);
    const h = range(summary.height);
    if (w) facts.push({ label: "Width (px)", value: w });
    if (h) facts.push({ label: "Height (px)", value: h });
    const modes = summary.modes;
    if (modes && typeof modes === "object") {
      const text = Object.entries(modes as Record<string, unknown>)
        .filter((e): e is [string, number] => num(e[1]) !== null)
        .map(([mode, n]) => `${mode} ${formatStat(n)}`)
        .join(", ");
      if (text) facts.push({ label: "Color modes", value: text });
    }
  } else if (num(summary.non_empty_lines) !== null) {
    count("Non-empty lines", summary.non_empty_lines);
    count("Duplicate lines", summary.duplicate_lines, true);
    const r = range(summary.chars_per_line);
    if (r) facts.push({ label: "Characters per line", value: r });
  }
  return facts;
}

/** Per-column mean/std/min/max for tabular datasets, keyed by column name. */
export function columnStats(
  summary: Record<string, unknown> | null | undefined,
): Record<string, ColumnStats> {
  const raw = summary?.numeric_stats;
  if (!raw || typeof raw !== "object") return {};
  const out: Record<string, ColumnStats> = {};
  for (const [name, value] of Object.entries(raw as Record<string, unknown>)) {
    if (!value || typeof value !== "object") continue;
    const v = value as Record<string, unknown>;
    out[name] = { mean: num(v.mean), std: num(v.std), min: num(v.min), max: num(v.max) };
  }
  return out;
}
