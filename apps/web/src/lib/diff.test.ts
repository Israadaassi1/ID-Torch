import { describe, expect, it } from "vitest";

import { collapseUnchanged, diffStats, lineDiff, type DiffOp } from "./diff";

const texts = (ops: DiffOp[], type: DiffOp["type"]) => ops.filter((o) => o.type === type).map((o) => o.text);
const rebuild = (ops: DiffOp[], side: "old" | "new") =>
  ops.filter((o) => o.type === "same" || o.type === (side === "old" ? "del" : "add")).map((o) => o.text);

describe("lineDiff", () => {
  it("marks identical text as all unchanged", () => {
    const ops = lineDiff("a\nb\nc", "a\nb\nc");
    expect(ops.every((o) => o.type === "same")).toBe(true);
    expect(diffStats(ops)).toEqual({ added: 0, removed: 0 });
  });

  it("finds an insertion, a deletion and a replacement", () => {
    expect(texts(lineDiff("a\nc", "a\nb\nc"), "add")).toEqual(["b"]);
    expect(texts(lineDiff("a\nb\nc", "a\nc"), "del")).toEqual(["b"]);
    const replaced = lineDiff("a\nOLD\nc", "a\nNEW\nc");
    expect(texts(replaced, "del")).toEqual(["OLD"]);
    expect(texts(replaced, "add")).toEqual(["NEW"]);
  });

  it("reconstructs both inputs exactly from the ops", () => {
    const before = "# Title\nintro\n\n## Usage\nrun it\n\n## License\nMIT";
    const after = "# Title\nnew intro\n\n## Usage\nrun it\nand again\n\n## Notes\nx\n\n## License\nMIT";
    const ops = lineDiff(before, after);
    expect(rebuild(ops, "old").join("\n")).toBe(before);
    expect(rebuild(ops, "new").join("\n")).toBe(after);
  });

  it("handles empty sides", () => {
    expect(texts(lineDiff("", "x\ny"), "add")).toEqual(["x", "y"]);
    expect(texts(lineDiff("x\ny", ""), "del")).toEqual(["x", "y"]);
  });

  it("does not hang on huge unrelated inputs: falls back to one replaced block", () => {
    const a = Array.from({ length: 3000 }, (_, i) => `a${i}`).join("\n");
    const b = Array.from({ length: 3000 }, (_, i) => `b${i}`).join("\n");
    const ops = lineDiff(a, b);
    expect(diffStats(ops)).toEqual({ added: 3000, removed: 3000 });
  });

  it("keeps a shared head and tail out of the expensive middle", () => {
    const shared = Array.from({ length: 5000 }, (_, i) => `same${i}`);
    const before = [...shared, "OLD", ...shared].join("\n");
    const after = [...shared, "NEW", ...shared].join("\n");
    const ops = lineDiff(before, after);
    expect(diffStats(ops)).toEqual({ added: 1, removed: 1 });
  });
});

describe("collapseUnchanged", () => {
  it("folds long unchanged runs into gaps and keeps context around changes", () => {
    const before = Array.from({ length: 20 }, (_, i) => `l${i}`).join("\n");
    const lines = before.split("\n");
    lines[10] = "CHANGED";
    const segments = collapseUnchanged(lineDiff(before, lines.join("\n")), 2);
    expect(segments.map((s) => s.kind)).toEqual(["gap", "lines", "gap"]);
    const gaps = segments.filter((s): s is { kind: "gap"; count: number } => s.kind === "gap");
    expect(gaps.map((g) => g.count)).toEqual([8, 7]);
    const shown = segments.find((s) => s.kind === "lines");
    // 2 before + del + add + 2 after
    expect(shown && shown.kind === "lines" ? shown.ops.length : 0).toBe(6);
  });

  it("returns a single gap when nothing changed and one segment when everything did", () => {
    expect(collapseUnchanged(lineDiff("a\nb", "a\nb"))).toEqual([{ kind: "gap", count: 2 }]);
    expect(collapseUnchanged(lineDiff("a", "b")).map((s) => s.kind)).toEqual(["lines"]);
  });
});
