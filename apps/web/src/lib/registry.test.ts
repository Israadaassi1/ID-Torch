import { describe, expect, it } from "vitest";

import { productionVersion, stageActions, type StageVersion } from "./registry";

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
