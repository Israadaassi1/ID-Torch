/** Line diff for comparing two versions of a generated document (FR-15.3). */

export type DiffOp = { type: "same" | "add" | "del"; text: string };

// The middle section (after trimming the shared head and tail) is diffed with an
// O(n*m) table; beyond this many cells it is reported as one replaced block
// instead, which keeps a pathological input from freezing the tab.
const MAX_CELLS = 1_000_000;

export function lineDiff(before: string, after: string): DiffOp[] {
  const a = before.split("\n");
  const b = after.split("\n");

  let head = 0;
  while (head < a.length && head < b.length && a[head] === b[head]) head++;
  let tail = 0;
  while (
    tail < a.length - head &&
    tail < b.length - head &&
    a[a.length - 1 - tail] === b[b.length - 1 - tail]
  ) {
    tail++;
  }

  const midA = a.slice(head, a.length - tail);
  const midB = b.slice(head, b.length - tail);
  const ops: DiffOp[] = a.slice(0, head).map((text) => ({ type: "same", text }));
  ops.push(...diffMiddle(midA, midB));
  ops.push(...a.slice(a.length - tail).map((text): DiffOp => ({ type: "same", text })));
  return ops;
}

function diffMiddle(a: string[], b: string[]): DiffOp[] {
  if (a.length === 0) return b.map((text) => ({ type: "add", text }));
  if (b.length === 0) return a.map((text) => ({ type: "del", text }));
  if (a.length * b.length > MAX_CELLS) {
    return [...a.map((text): DiffOp => ({ type: "del", text })), ...b.map((text): DiffOp => ({ type: "add", text }))];
  }

  // lcs[i][j] = length of the longest common subsequence of a[i..] and b[j..].
  const cols = b.length + 1;
  const lcs = new Uint32Array((a.length + 1) * cols);
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lcs[i * cols + j] =
        a[i] === b[j]
          ? lcs[(i + 1) * cols + j + 1] + 1
          : Math.max(lcs[(i + 1) * cols + j], lcs[i * cols + j + 1]);
    }
  }

  const ops: DiffOp[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      ops.push({ type: "same", text: a[i] });
      i++;
      j++;
    } else if (lcs[(i + 1) * cols + j] >= lcs[i * cols + j + 1]) {
      ops.push({ type: "del", text: a[i++] });
    } else {
      ops.push({ type: "add", text: b[j++] });
    }
  }
  while (i < a.length) ops.push({ type: "del", text: a[i++] });
  while (j < b.length) ops.push({ type: "add", text: b[j++] });
  return ops;
}

export function diffStats(ops: readonly DiffOp[]): { added: number; removed: number } {
  let added = 0;
  let removed = 0;
  for (const op of ops) {
    if (op.type === "add") added++;
    else if (op.type === "del") removed++;
  }
  return { added, removed };
}

export type DiffSegment =
  | { kind: "lines"; ops: DiffOp[] }
  | { kind: "gap"; count: number };

/** Keep `context` unchanged lines around each change and fold the rest into
 * "N unchanged lines" gaps, so a two-line edit in a long README stays readable. */
export function collapseUnchanged(ops: readonly DiffOp[], context = 2): DiffSegment[] {
  const keep = new Array<boolean>(ops.length).fill(false);
  ops.forEach((op, i) => {
    if (op.type === "same") return;
    for (let k = Math.max(0, i - context); k <= Math.min(ops.length - 1, i + context); k++) keep[k] = true;
  });

  const segments: DiffSegment[] = [];
  let run: DiffOp[] = [];
  let gap = 0;
  const flushRun = () => {
    if (run.length) segments.push({ kind: "lines", ops: run });
    run = [];
  };
  const flushGap = () => {
    if (gap) segments.push({ kind: "gap", count: gap });
    gap = 0;
  };
  ops.forEach((op, i) => {
    if (keep[i]) {
      flushGap();
      run.push(op);
    } else {
      flushRun();
      gap++;
    }
  });
  flushRun();
  flushGap();
  return segments;
}
