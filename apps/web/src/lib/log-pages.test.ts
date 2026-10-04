import { describe, expect, it, vi } from "vitest";

import { fetchAllLogs, mergeLogs, tailLines, type LogLine, type LogPage } from "./log-pages";

const lines = (from: number, to: number): LogLine[] =>
  Array.from({ length: to - from + 1 }, (_, i) => ({ seq: from + i, line: `l${from + i}` }));

/** A fake server holding `total` lines that honours after_seq and a page size. */
function server(total: number, pageSize: number) {
  return vi.fn(async (after: number): Promise<LogPage> => {
    const page = lines(after + 1, Math.min(total, after + pageSize));
    return { lines: page.length ? page : [], last_seq: page.length ? page[page.length - 1].seq : after };
  });
}

describe("fetchAllLogs", () => {
  it("returns a short log in one request", async () => {
    const fetchPage = server(3, 5);
    const out = await fetchAllLogs(fetchPage, { pageSize: 5 });
    expect(out.lines.map((l) => l.seq)).toEqual([1, 2, 3]);
    expect(out.truncated).toBe(false);
    expect(fetchPage).toHaveBeenCalledTimes(1);
  });

  it("follows the cursor across pages and gets every line, in order", async () => {
    const fetchPage = server(12, 5);
    const out = await fetchAllLogs(fetchPage, { pageSize: 5 });
    expect(out.lines).toHaveLength(12);
    expect(out.lines[11].seq).toBe(12);
    expect(fetchPage.mock.calls.map((c) => c[0])).toEqual([0, 5, 10]);
    expect(out.truncated).toBe(false);
  });

  it("stops on an exact page boundary after one confirming empty request", async () => {
    const fetchPage = server(10, 5);
    const out = await fetchAllLogs(fetchPage, { pageSize: 5 });
    expect(out.lines).toHaveLength(10);
    expect(out.truncated).toBe(false);
    expect(fetchPage).toHaveBeenCalledTimes(3);
  });

  it("caps the number of requests and reports truncation", async () => {
    const fetchPage = server(1000, 5);
    const out = await fetchAllLogs(fetchPage, { pageSize: 5, maxPages: 3 });
    expect(out.lines).toHaveLength(15);
    expect(out.truncated).toBe(true);
    expect(fetchPage).toHaveBeenCalledTimes(3);
  });

  it("does not loop forever if the cursor never advances", async () => {
    const stuck = vi.fn(async (): Promise<LogPage> => ({ lines: lines(1, 5), last_seq: 0 }));
    const out = await fetchAllLogs(stuck, { pageSize: 5, maxPages: 50 });
    expect(stuck).toHaveBeenCalledTimes(1);
    expect(out.truncated).toBe(true);
  });

  it("handles an empty log", async () => {
    const out = await fetchAllLogs(server(0, 5), { pageSize: 5 });
    expect(out).toEqual({ lines: [], truncated: false });
  });
});

describe("mergeLogs", () => {
  it("de-duplicates by seq and sorts, preferring the later source", () => {
    const rest = [{ seq: 2, line: "old" }, { seq: 1, line: "a" }];
    const live = [{ seq: 2, line: "new" }, { seq: 3, line: "c" }];
    expect(mergeLogs(rest, live)).toEqual([
      { seq: 1, line: "a" },
      { seq: 2, line: "new" },
      { seq: 3, line: "c" },
    ]);
  });
});

describe("tailLines", () => {
  it("keeps the newest lines and counts the hidden ones", () => {
    const { shown, hidden } = tailLines(lines(1, 10), 4);
    expect(shown.map((l) => l.seq)).toEqual([7, 8, 9, 10]);
    expect(hidden).toBe(6);
  });
  it("shows everything when under the cap", () => {
    expect(tailLines(lines(1, 3), 10)).toEqual({ shown: lines(1, 3), hidden: 0 });
  });
});
