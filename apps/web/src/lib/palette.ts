/** Command palette logic (docs/07-ui-ux-spec.md §3): ranking, filtering and
 * keyboard navigation, kept free of React so it is easy to test. */

export type PaletteGroup = "Navigate" | "Projects" | "Actions" | "Ask AI";

export type PaletteItem = {
  id: string;
  label: string;
  group: PaletteGroup;
  /** Extra words that should match but aren't shown ("train" → "start training"). */
  keywords?: string;
  hint?: string;
  run: () => void;
};

const GROUP_ORDER: PaletteGroup[] = ["Navigate", "Projects", "Actions", "Ask AI"];

/** Score how well `query` matches `text`; -1 means no match. Prefix beats
 * word-start beats substring beats scattered characters, and shorter text
 * wins ties so "Data" outranks "Database migration". */
export function matchScore(query: string, text: string): number {
  const q = query.trim().toLowerCase();
  if (!q) return 0;
  const t = text.toLowerCase();
  const penalty = Math.min(t.length, 50) / 100;
  if (t.startsWith(q)) return 100 - penalty;
  if (t.split(/[\s/_-]+/).some((word) => word.startsWith(q))) return 80 - penalty;
  if (t.includes(q)) return 60 - penalty;
  // Subsequence: every query character appears in order.
  let at = 0;
  for (const ch of q) {
    at = t.indexOf(ch, at);
    if (at === -1) return -1;
    at++;
  }
  return 30 - penalty;
}

function itemScore(query: string, item: PaletteItem): number {
  const own = matchScore(query, item.label);
  const viaKeywords = item.keywords ? matchScore(query, item.keywords) - 10 : -1;
  return Math.max(own, viaKeywords);
}

/** Filter and rank items for a query. An empty query keeps the given order but
 * groups items; the "Ask AI" fallback is excluded here and added by the caller
 * so it always stays last regardless of score. */
export function filterItems(items: PaletteItem[], query: string): PaletteItem[] {
  const q = query.trim();
  const scored = items
    .map((item, index) => ({ item, index, score: q ? itemScore(q, item) : 0 }))
    .filter((s) => s.score >= 0);
  scored.sort((a, b) => {
    if (q && b.score !== a.score) return b.score - a.score;
    const g = GROUP_ORDER.indexOf(a.item.group) - GROUP_ORDER.indexOf(b.item.group);
    return g !== 0 ? g : a.index - b.index;
  });
  return scored.map((s) => s.item);
}

/** Move the highlighted row, wrapping at both ends; safe for an empty list. */
export function moveIndex(current: number, delta: -1 | 1, length: number): number {
  if (length <= 0) return 0;
  return (current + delta + length) % length;
}

/** Keep the highlight inside the list when the result count shrinks. */
export function clampIndex(index: number, length: number): number {
  return length <= 0 ? 0 : Math.min(Math.max(index, 0), length - 1);
}

/** ⌘K on macOS, Ctrl+K elsewhere. */
export function isPaletteShortcut(e: {
  key: string;
  metaKey: boolean;
  ctrlKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
}): boolean {
  return e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey;
}
