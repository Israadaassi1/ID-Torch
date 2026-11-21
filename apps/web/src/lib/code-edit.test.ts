import { describe, expect, it } from "vitest";

import { selectionMatches, selectionOf, spliceLines } from "./code-edit";

const SOURCE = [
  "import torch.nn as nn", // 1
  "", // 2
  "", // 3
  "class Net(nn.Module):", // 4
  "    def __init__(self):", // 5
  "        super().__init__()", // 6
  "        self.conv = nn.Conv2d(3, 16, kernel_size=3)", // 7
  "        self.head = nn.Linear(16, 2)", // 8
  "", // 9
  "    def forward(self, x):", // 10
  "        x = self.conv(x)", // 11
  "        return self.head(x.flatten(1))", // 12
].join("\n");

describe("selectionOf", () => {
  it("is 1-based and inclusive, matching Monaco and the server", () => {
    expect(selectionOf(SOURCE, 1, 1)).toBe("import torch.nn as nn");
    expect(selectionOf(SOURCE, 7, 7)).toBe(
      "        self.conv = nn.Conv2d(3, 16, kernel_size=3)",
    );
    expect(selectionOf(SOURCE, 7, 8)).toBe(
      "        self.conv = nn.Conv2d(3, 16, kernel_size=3)\n        self.head = nn.Linear(16, 2)",
    );
    // The last line is reachable — an exclusive end would silently drop it.
    expect(selectionOf(SOURCE, 12, 12)).toBe("        return self.head(x.flatten(1))");
  });
});

describe("spliceLines", () => {
  it("replaces exactly the selected range", () => {
    const next = spliceLines(SOURCE, 7, 7, "        self.conv = nn.Conv2d(3, 32, kernel_size=3)");
    expect(next.split("\n")[6]).toBe("        self.conv = nn.Conv2d(3, 32, kernel_size=3)");
    // Neighbours untouched.
    expect(next.split("\n")[5]).toBe("        super().__init__()");
    expect(next.split("\n")[7]).toBe("        self.head = nn.Linear(16, 2)");
    expect(next.split("\n")).toHaveLength(12);
  });

  it("handles a replacement with a different line count", () => {
    const next = spliceLines(SOURCE, 7, 8, "        self.net = nn.Identity()");
    expect(next.split("\n")).toHaveLength(11); // two lines became one
    expect(next).toContain("        self.net = nn.Identity()");
    expect(next).not.toContain("nn.Linear(16, 2)");
  });

  it("round-trips: replacing a range with its own text reproduces the file", () => {
    // The property that stands between an off-by-one and a mangled model file.
    const lines = SOURCE.split("\n");
    for (let start = 1; start <= lines.length; start++) {
      for (let end = start; end <= lines.length; end++) {
        const same = spliceLines(SOURCE, start, end, selectionOf(SOURCE, start, end));
        expect(same, `${start}-${end}`).toBe(SOURCE);
      }
    }
  });

  it("can replace the whole file or a single empty line", () => {
    expect(spliceLines(SOURCE, 1, 12, "pass")).toBe("pass");
    expect(spliceLines(SOURCE, 2, 2, "# spacer").split("\n")[1]).toBe("# spacer");
  });
});

describe("selectionMatches", () => {
  it("accepts an unchanged selection and rejects a drifted one", () => {
    const original = selectionOf(SOURCE, 7, 7);
    expect(selectionMatches(SOURCE, 7, 7, original)).toBe(true);

    // The user kept typing while the request was in flight: the same line
    // numbers now hold different text, so applying the proposal would
    // overwrite an edit the model never saw.
    const edited = spliceLines(SOURCE, 7, 7, "        self.conv = nn.Conv2d(3, 64, 5)");
    expect(selectionMatches(edited, 7, 7, original)).toBe(false);
  });

  it("rejects a range that has moved even when the text still exists", () => {
    const original = selectionOf(SOURCE, 7, 7);
    // A line inserted above shifts the selection down by one.
    const shifted = spliceLines(SOURCE, 1, 1, "import torch\nimport torch.nn as nn");
    expect(selectionMatches(shifted, 7, 7, original)).toBe(false);
    expect(selectionMatches(shifted, 8, 8, original)).toBe(true);
  });
});
