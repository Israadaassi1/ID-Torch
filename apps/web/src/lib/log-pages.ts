/** Paging for run logs (FR-7.5). The API returns lines in ascending `seq` order
 * with an `after_seq` cursor and a per-request cap, so a long run needs several
 * requests; without paging a reload would only ever show the first page. */

export type LogLine = { seq: number; line: string };
export type LogPage = { lines: LogLine[]; last_seq: number };

export const LOG_PAGE_SIZE = 1000;
/** Upper bound on requests per load: 20 pages = 20,000 lines. */
export const LOG_MAX_PAGES = 20;

/** Fetch pages from the start until the log is exhausted (a short page) or the
 * page cap is reached. `truncated` means lines remain that were not fetched. */
export async function fetchAllLogs(
  fetchPage: (afterSeq: number) => Promise<LogPage>,
  opts: { pageSize?: number; maxPages?: number } = {},
): Promise<{ lines: LogLine[]; truncated: boolean }> {
  const pageSize = opts.pageSize ?? LOG_PAGE_SIZE;
  const maxPages = opts.maxPages ?? LOG_MAX_PAGES;
  const lines: LogLine[] = [];
  let after = 0;
  for (let page = 0; page < maxPages; page++) {
    const res = await fetchPage(after);
    lines.push(...res.lines);
    if (res.lines.length < pageSize) return { lines, truncated: false };
    // A full page whose cursor didn't advance would loop forever; stop instead.
    if (res.last_seq <= after) return { lines, truncated: true };
    after = res.last_seq;
  }
  return { lines, truncated: true };
}

/** Merge REST-loaded and live-streamed lines: de-duplicated by `seq`, ordered. */
export function mergeLogs(...sources: readonly (readonly LogLine[])[]): LogLine[] {
  const bySeq = new Map<number, LogLine>();
  for (const source of sources) for (const l of source) bySeq.set(l.seq, l);
  return [...bySeq.values()].sort((a, b) => a.seq - b.seq);
}

/** Only the newest `max` lines are rendered; `hidden` counts the rest. */
export function tailLines(lines: readonly LogLine[], max = 1000): { shown: LogLine[]; hidden: number } {
  const hidden = Math.max(0, lines.length - max);
  return { shown: hidden ? lines.slice(hidden) : [...lines], hidden };
}
