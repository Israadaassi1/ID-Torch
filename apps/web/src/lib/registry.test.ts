import { describe, expect, it } from "vitest";

import {
  compareVersions,
  productionVersion,
  stageActions,
  type ComparableVersion,
  type StageVersion,
} from "./registry";

const v = (version: number, stage: string): StageVersion => ({ id: `id${version}`, version, stage });

describe("stageActions", () => {
  it("offers promote (no confirm) when nothing is in production", () => {
    const versions = [v(2, "staging"), v(1, "none")];
    const actions = stageActions(versions[0], versions);
    const promote = actions.find((a) => a.stage === "production")!;
    expect(promote.label).toBe("Promote to production");
    expect(promote.confirm).toBeUndefined();
  });

  it("warns who gets demoted when promoting over an incumbent", () => {
    const versions = [v(3, "staging"), v(2, "production"), v(1, "none")];
    const promote = stageActions(versions[0], versions).find((a) => a.stage === "production")!;
    expect(promote.label).toBe("Promote to production");
    expect(promote.confirm).toMatch(/v2 is in production and will move to "none"/);
  });

  it("names an older version's promotion a rollback", () => {
    const versions = [v(3, "production"), v(2, "none"), v(1, "none")];
    const rollback = stageActions(versions[2], versions).find((a) => a.stage === "production")!;
    expect(rollback.label).toBe("Roll back production to v1");
    expect(rollback.confirm).toMatch(/v3 is in production/);
  });

  it("never offers the current stage", () => {
    const versions = [v(2, "production"), v(1, "archived")];
    expect(stageActions(versions[0], versions).map((a) => a.stage)).toEqual(["staging", "none", "archived"]);
    expect(stageActions(versions[1], versions).map((a) => a.stage)).toEqual(["production", "staging", "none"]);
  });

  it("confirms before removing or archiving the production label", () => {
    const versions = [v(2, "production")];
    const actions = stageActions(versions[0], versions);
    expect(actions.find((a) => a.stage === "none")!.confirm).toBeDefined();
    expect(actions.find((a) => a.stage === "archived")!.confirm).toBeDefined();
    expect(actions.find((a) => a.stage === "staging")!.confirm).toBeUndefined();
  });
});

describe("productionVersion", () => {
  it("finds it in any order, or returns undefined", () => {
    expect(productionVersion([v(1, "none"), v(2, "production")])?.version).toBe(2);
    expect(productionVersion([v(1, "none")])).toBeUndefined();
  });
});

const cv = (overrides: Partial<ComparableVersion>): ComparableVersion => ({
  id: "id",
  version: 1,
  stage: "none",
  created_at: "2026-10-01T00:00:00Z",
  size_bytes: null,
  signature: null,
  metrics: null,
  ...overrides,
});

describe("compareVersions", () => {
  it("returns nothing for fewer than two versions", () => {
    expect(compareVersions([])).toEqual([]);
    expect(compareVersions([cv({ version: 1 })])).toEqual([]);
  });

  it("summarizes the architecture from each version's signature", () => {
    const rows = compareVersions([
      cv({ id: "a", version: 1, signature: { input_shape: [3, 32, 32], output_shape: [10], total_params: 1200 } }),
      cv({ id: "b", version: 2, signature: { input_shape: [3, 32, 32], output_shape: [10], total_params: 4800 } }),
    ]);
    expect(rows.find((r) => r.label === "Parameters")?.values).toEqual([1200, 4800]);
    expect(rows.find((r) => r.label === "Input shape")?.values).toEqual(["[3, 32, 32]", "[3, 32, 32]"]);
    expect(rows.find((r) => r.label === "Output shape")?.values).toEqual(["[10]", "[10]"]);
  });

  it("computes metric deltas against the first version", () => {
    const rows = compareVersions([
      cv({ id: "a", version: 1, metrics: { name: "val_accuracy", value: 0.8 } }),
      cv({ id: "b", version: 2, metrics: { name: "val_accuracy", value: 0.93 } }),
      cv({ id: "c", version: 3, metrics: { name: "val_accuracy", value: 0.75 } }),
    ]);
    const metricRow = rows.find((r) => r.label === "val_accuracy")!;
    expect(metricRow.values).toEqual([0.8, 0.93, 0.75]);
    expect(metricRow.deltas![0]).toBeCloseTo(0);
    expect(metricRow.deltas![1]).toBeCloseTo(0.13);
    expect(metricRow.deltas![2]).toBeCloseTo(-0.05);
  });

  it("handles versions that optimized different metrics without mixing them up", () => {
    const rows = compareVersions([
      cv({ id: "a", version: 1, metrics: { name: "val_accuracy", value: 0.9 } }),
      cv({ id: "b", version: 2, metrics: { name: "val_mse", value: 0.2 } }),
    ]);
    expect(rows.find((r) => r.label === "val_accuracy")?.values).toEqual([0.9, null]);
    expect(rows.find((r) => r.label === "val_mse")?.values).toEqual([null, 0.2]);
  });

  it("leaves parameters and shapes null when a version has no signature", () => {
    const rows = compareVersions([cv({ id: "a", version: 1 }), cv({ id: "b", version: 2 })]);
    expect(rows.find((r) => r.label === "Parameters")?.values).toEqual([null, null]);
    expect(rows.find((r) => r.label === "Input shape")?.values).toEqual([null, null]);
  });

  it("never emits a metric row when nothing being compared has metrics", () => {
    const rows = compareVersions([cv({ id: "a", version: 1 }), cv({ id: "b", version: 2 })]);
    expect(rows.some((r) => !["Version", "Stage", "Registered", "Parameters", "Input shape", "Output shape", "Checkpoint size"].includes(r.label))).toBe(false);
  });
});
