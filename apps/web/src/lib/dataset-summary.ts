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
  } else if (num(summary.profiled_audio) !== null) {
    count("Clips profiled", summary.profiled_audio);
    count("Unreadable headers", summary.unprobed, true);
    count("Duplicate groups", summary.duplicate_groups, true);
    pushDuration(facts, summary);
    const rates = tally(summary.sample_rates, " Hz");
    if (rates) facts.push({ label: "Sample rates", value: rates, warn: rates.includes(",") });
    const channels = tally(summary.channels, " ch");
    if (channels) facts.push({ label: "Channels", value: channels });
    const codecs = tally(summary.codecs);
    if (codecs) facts.push({ label: "Codecs", value: codecs });
  } else if (num(summary.profiled_videos) !== null) {
    count("Videos profiled", summary.profiled_videos);
    count("Unreadable headers", summary.unprobed, true);
    count("Duplicate groups", summary.duplicate_groups, true);
    pushDuration(facts, summary);
    const resolutions = tally(summary.resolutions);
    if (resolutions) facts.push({ label: "Resolutions", value: resolutions });
    const fps = range(summary.frame_rate);
    if (fps) facts.push({ label: "Frame rate (fps)", value: fps });
    const codecs = tally(summary.codecs);
    if (codecs) facts.push({ label: "Codecs", value: codecs });
  } else if (num(summary.non_empty_lines) !== null) {
    count("Non-empty lines", summary.non_empty_lines);
    count("Duplicate lines", summary.duplicate_lines, true);
    const r = range(summary.chars_per_line);
    if (r) facts.push({ label: "Characters per line", value: r });
    count("Tokens", summary.total_tokens);
    count("Vocabulary size", summary.vocabulary_size);
    const t = range(summary.tokens_per_line);
    if (t) facts.push({ label: "Tokens per line", value: t });
  }
  return facts;
}

/** "16000 Hz ×120, 44100 Hz ×3" from a {value: count} object, most common
 * first; null when there is nothing to show. Sorted here rather than trusting
 * the backend's order, because JS enumerates integer-like keys ("16000")
 * in ascending numeric order no matter how the JSON listed them. */
function tally(raw: unknown, unit = ""): string | null {
  if (!raw || typeof raw !== "object") return null;
  const text = Object.entries(raw as Record<string, unknown>)
    .filter((e): e is [string, number] => num(e[1]) !== null)
    .sort((a, b) => b[1] - a[1])
    .map(([value, n]) => `${value}${unit} ×${formatStat(n)}`)
    .join(", ");
  return text || null;
}

/** Seconds as "45.2 s", "3 min 05 s" or "2 h 03 min" — a dataset's total
 * length is read in hours, a single clip's in seconds. */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return "—";
  }
  // Round before picking the unit, so 59.97 can't print as "60 s".
  const shown = Number(seconds.toFixed(seconds < 10 ? 2 : 1));
  if (shown < 60) return `${formatStat(shown)} s`;
  const whole = Math.round(seconds);
  const pad = (n: number) => String(n).padStart(2, "0");
  if (whole < 3600) return `${Math.floor(whole / 60)} min ${pad(whole % 60)} s`;
  return `${Math.floor(whole / 3600)} h ${pad(Math.floor((whole % 3600) / 60))} min`;
}

function pushDuration(facts: Fact[], summary: Record<string, unknown>) {
  const total = num(summary.total_duration_seconds);
  if (total !== null) facts.push({ label: "Total duration", value: formatDuration(total) });
  const d = summary.duration_seconds;
  if (d && typeof d === "object") {
    const dist = d as Record<string, unknown>;
    const [min, max, mean] = [num(dist.min), num(dist.max), num(dist.mean)];
    if (min !== null && max !== null) {
      const avg = mean === null ? "" : ` (avg ${formatDuration(mean)})`;
      facts.push({ label: "Duration", value: `${formatDuration(min)}–${formatDuration(max)}${avg}` });
    }
  }
  const estimated = num(summary.estimated_durations);
  if (estimated !== null && estimated > 0) {
    facts.push({ label: "Estimated durations", value: formatStat(estimated) });
  }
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
