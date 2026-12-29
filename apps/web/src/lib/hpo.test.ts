import { describe, expect, it } from "vitest";

import {
  MIN_TRIALS_FOR_INFLUENCE,
  axisPosition,
  buildAxes,
  directionOf,
  formatAxisValue,
  paramInfluence,
  parallelModel,
  scored,
  type Trial,
} from "./hpo";

const trial = (number: number, params: Record<string, unknown>, value: number | null, state = "COMPLETE"): Trial => ({
  number,
  params,
  value,
  state,
});

describe("directionOf", () => {
  it("reads the study objective, defaulting to maximize", () => {
    expect(directionOf({ direction: "minimize" })).toBe("minimize");
    expect(directionOf({ direction: "maximize" })).toBe("maximize");
    expect(directionOf({})).toBe("maximize");
    expect(directionOf(undefined)).toBe("maximize");
  });
});

describe("buildAxes", () => {
  const trials = [
    trial(0, { lr: 0.0001, opt: "sgd", layers: 2, flag: true }, 0.5),
    trial(1, { lr: 0.1, opt: "adam", layers: 4, flag: false }, 0.7),
    trial(2, { lr: 0.01, opt: "adam", layers: 3, flag: true }, 0.8),
  ];
  const axes = Object.fromEntries(buildAxes(trials).map((a) => [a.name, a]));

  it("treats all-number parameters as numeric, using a log scale over 2+ decades", () => {
    expect(axes.lr).toMatchObject({ kind: "numeric", log: true, min: 0.0001, max: 0.1 });
    expect(axes.layers).toMatchObject({ kind: "numeric", log: false, min: 2, max: 4 });
  });

  it("treats strings and booleans as categorical, alphabetically", () => {
    expect(axes.opt).toMatchObject({ kind: "categorical", categories: ["adam", "sgd"] });
    expect(axes.flag.categories).toEqual(["false", "true"]);
  });

  it("does not use a log scale when values are not all positive", () => {
    const a = buildAxes([trial(0, { x: -1 }, 1), trial(1, { x: 1000 }, 2)])[0];
    expect(a.log).toBe(false);
  });

  it("keeps parameter order of first appearance", () => {
    expect(buildAxes([trial(0, { b: 1, a: 2 }, 1)]).map((a) => a.name)).toEqual(["b", "a"]);
  });
});

describe("axisPosition", () => {
  const [lr, opt] = buildAxes([
    trial(0, { lr: 0.0001, opt: "a" }, 1),
    trial(1, { lr: 0.1, opt: "c" }, 2),
    trial(2, { lr: 0.01, opt: "b" }, 3),
  ]);

  it("spaces a log axis by magnitude, not by value", () => {
    expect(axisPosition(lr, 0.0001)).toBe(0);
    expect(axisPosition(lr, 0.1)).toBe(1);
    expect(axisPosition(lr, 0.01)).toBeCloseTo(2 / 3);
  });

  it("spreads categories evenly, and centres a lone category or a flat axis", () => {
    expect(axisPosition(opt, "a")).toBe(0);
    expect(axisPosition(opt, "b")).toBe(0.5);
    expect(axisPosition(opt, "c")).toBe(1);
    expect(axisPosition(buildAxes([trial(0, { k: "x" }, 1)])[0], "x")).toBe(0.5);
    expect(axisPosition(buildAxes([trial(0, { n: 3 }, 1)])[0], 3)).toBe(0.5);
  });

  it("returns null for missing or unknown values", () => {
    expect(axisPosition(lr, undefined)).toBeNull();
    expect(axisPosition(lr, "text")).toBeNull();
    expect(axisPosition(opt, "zzz")).toBeNull();
  });
});

describe("parallelModel", () => {
  const trials = [
    trial(0, { lr: 0.1 }, 0.5),
    trial(1, { lr: 0.01 }, 0.9),
    trial(2, { lr: 0.001 }, 0.7),
    trial(3, { lr: 0.5 }, null, "PRUNED"),
  ];

  it("leaves out trials without a value and reports how many", () => {
    const m = parallelModel(trials, "maximize");
    expect(m.lines.map((l) => l.number)).toEqual([0, 1, 2]);
    expect(m.hidden).toBe(1);
  });

  it("scores quality so the best trial is 1, for either direction", () => {
    const max = parallelModel(trials, "maximize");
    expect(max.lines.find((l) => l.number === 1)).toMatchObject({ quality: 1, isBest: true });
    expect(max.lines.find((l) => l.number === 0)?.quality).toBe(0);

    const min = parallelModel(trials, "minimize");
    expect(min.lines.find((l) => l.number === 0)).toMatchObject({ quality: 1, isBest: true });
    expect(min.lines.find((l) => l.number === 1)?.quality).toBe(0);
  });

  it("handles a study where every trial scored the same, and an empty study", () => {
    const flat = parallelModel([trial(0, { a: 1 }, 2), trial(1, { a: 2 }, 2)], "maximize");
    expect(flat.lines.every((l) => l.quality === 1)).toBe(true);
    expect(parallelModel([], "maximize")).toMatchObject({ lines: [], axes: [], hidden: 0 });
  });

  it("gives a null position where a trial lacks a parameter", () => {
    const m = parallelModel([trial(0, { a: 1, b: 2 }, 1), trial(1, { a: 3 }, 2)], "maximize");
    expect(m.lines[1].positions).toEqual([1, null]);
  });
});

describe("paramInfluence", () => {
  // objective rises with lr (monotone), is unrelated to dropout, and depends on optimizer.
  const trials = Array.from({ length: 12 }, (_, i) =>
    trial(
      i,
      { lr: 0.001 * (i + 1), dropout: [0.3, 0.1, 0.4, 0.2, 0.5, 0.15][i % 6], opt: i % 2 === 0 ? "adam" : "sgd" },
      i * 0.1 + (i % 2 === 0 ? 0.05 : 0),
    ),
  );
  const result = paramInfluence(trials);
  const by = Object.fromEntries(result.map((r) => [r.name, r]));

  it("ranks a monotone parameter as highly influential", () => {
    expect(by.lr.influence).toBeGreaterThan(0.9);
    expect(result[0].name).toBe("lr");
  });

  it("scores an unrelated parameter as weak", () => {
    expect(by.dropout.influence).toBeLessThan(0.4);
  });

  it("scores a categorical parameter by how much its groups differ", () => {
    const split = Array.from({ length: 10 }, (_, i) => trial(i, { opt: i < 5 ? "adam" : "sgd" }, i < 5 ? 0.9 : 0.1));
    expect(paramInfluence(split)[0]).toMatchObject({ name: "opt", kind: "categorical" });
    expect(paramInfluence(split)[0].influence).toBeCloseTo(1);
  });

  it("returns 0 for a parameter that never changes, and stays within 0..1", () => {
    const same = Array.from({ length: 8 }, (_, i) => trial(i, { fixed: 5 }, i));
    expect(paramInfluence(same)[0].influence).toBe(0);
    for (const r of result) {
      expect(r.influence).toBeGreaterThanOrEqual(0);
      expect(r.influence).toBeLessThanOrEqual(1 + 1e-9);
    }
  });

  it("declines to guess from too few trials", () => {
    const few = Array.from({ length: MIN_TRIALS_FOR_INFLUENCE - 1 }, (_, i) => trial(i, { a: i }, i));
    expect(paramInfluence(few)).toEqual([]);
  });

  it("ignores unscored trials", () => {
    const withPruned = [...trials, trial(99, { lr: 5, dropout: 0.9, opt: "adam" }, null, "PRUNED")];
    expect(paramInfluence(withPruned)).toEqual(result);
    expect(scored(withPruned)).toHaveLength(12);
  });
});

describe("formatAxisValue", () => {
  it("keeps ordinary numbers plain and extremes in exponent form", () => {
    expect(formatAxisValue(0)).toBe("0");
    expect(formatAxisValue(0.0312)).toBe("0.0312");
    expect(formatAxisValue(0.00001234)).toBe("1.2e-5");
    expect(formatAxisValue(123456)).toBe("1.2e+5");
    expect(formatAxisValue(12)).toBe("12");
  });
});

describe("parallelModel best trial", () => {
  it("is never a pruned one, whose value is only where it was cut off", () => {
    const model = parallelModel(
      [trial(0, { lr: 0.1 }, 0.9, "pruned"), trial(1, { lr: 0.2 }, 0.8, "complete")],
      "maximize",
    );
    expect(model.lines.filter((l) => l.isBest).map((l) => l.number)).toEqual([1]);
  });
});
