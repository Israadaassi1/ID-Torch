import { describe, expect, it } from "vitest";

import { deployTone, latest, nextStep, type ProjectCounts } from "./overview";

const empty: ProjectCounts = {
  datasets: 0,
  models: 0,
  runs: 0,
  succeededRuns: 0,
  registry: 0,
  deployments: 0,
};

describe("nextStep", () => {
  it("walks the lifecycle in order", () => {
    expect(nextStep(empty)?.key).toBe("dataset");
    expect(nextStep({ ...empty, datasets: 1 })?.key).toBe("model");
    expect(nextStep({ ...empty, datasets: 1, models: 1 })?.key).toBe("train");
    expect(nextStep({ ...empty, datasets: 1, models: 1, runs: 2 })?.key).toBe("diagnose");
    expect(nextStep({ ...empty, datasets: 1, models: 1, runs: 2, succeededRuns: 1 })?.key).toBe(
      "register",
    );
    expect(
      nextStep({ datasets: 1, models: 1, runs: 2, succeededRuns: 1, registry: 1, deployments: 0 })
        ?.key,
    ).toBe("deploy");
  });

  it("returns null when the loop is complete", () => {
    expect(
      nextStep({ datasets: 1, models: 1, runs: 2, succeededRuns: 1, registry: 1, deployments: 1 }),
    ).toBeNull();
  });

  it("always names a section and a non-empty AI prompt", () => {
    const states: ProjectCounts[] = [
      empty,
      { ...empty, datasets: 1 },
      { ...empty, datasets: 1, models: 1 },
      { ...empty, datasets: 1, models: 1, runs: 1 },
      { ...empty, datasets: 1, models: 1, runs: 1, succeededRuns: 1 },
      { datasets: 1, models: 1, runs: 1, succeededRuns: 1, registry: 1, deployments: 0 },
    ];
    for (const s of states) {
      const step = nextStep(s)!;
      expect(step.segment).toMatch(/^(data|models|train|deploy)$/);
      expect(step.prompt.length).toBeGreaterThan(10);
    }
  });
});

describe("deployTone", () => {
  it("maps statuses to tones with a safe default", () => {
    expect(deployTone("healthy")).toBe("success");
    expect(deployTone("degraded")).toBe("warning");
    expect(deployTone("failed")).toBe("danger");
    expect(deployTone("stopped")).toBe("default");
    expect(deployTone("mystery")).toBe("default");
  });
});

describe("latest", () => {
  it("caps the list and tolerates undefined", () => {
    expect(latest([1, 2, 3, 4, 5], 3)).toEqual([1, 2, 3]);
    expect(latest(undefined)).toEqual([]);
  });
});
