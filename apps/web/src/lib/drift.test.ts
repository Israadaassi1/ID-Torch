import { describe, expect, it } from "vitest";

import { featureDrift, psiBarPercent, psiLevel, windowCounts } from "./drift";

describe("psiLevel", () => {
  it("uses the server thresholds (0.1 warning, 0.25 critical)", () => {
    expect(psiLevel(0.05)).toBe("ok");
    expect(psiLevel(0.1)).toBe("warning");
    expect(psiLevel(0.2499)).toBe("warning");
    expect(psiLevel(0.25)).toBe("critical");
  });
});

describe("featureDrift", () => {
  it("sorts worst-first and takes max from the report", () => {
    const out = featureDrift({
      per_feature_psi: { feature_0: 0.02, feature_1: 0.4, feature_2: 0.12 },
      max_psi: 0.4,
    });
    expect(out.features.map((f) => f.name)).toEqual(["feature_1", "feature_2", "feature_0"]);
    expect(out.max).toBe(0.4);
  });
  it("falls back to the worst feature when max_psi is absent", () => {
    expect(featureDrift({ per_feature_psi: { a: 0.3, b: 0.1 } }).max).toBe(0.3);
  });
  it("drops non-numeric entries and tolerates missing data", () => {
    expect(featureDrift({ per_feature_psi: { a: "x", b: null, c: 0.2 } }).features).toEqual([
      { name: "c", psi: 0.2, ksSignificant: false },
    ]);
    expect(featureDrift(null)).toEqual({ max: 0, features: [] });
    expect(featureDrift({ per_feature_psi: 5 })).toEqual({ max: 0, features: [] });
  });
  it("flags features the KS test also found significant", () => {
    const out = featureDrift({
      per_feature_psi: { feature_0: 0.02, feature_1: 0.4 },
      ks_significant_features: ["feature_1"],
    });
    expect(out.features).toEqual([
      { name: "feature_1", psi: 0.4, ksSignificant: true },
      { name: "feature_0", psi: 0.02, ksSignificant: false },
    ]);
  });
  it("treats a missing or malformed ks_significant_features as no flags", () => {
    expect(featureDrift({ per_feature_psi: { a: 0.1 } }).features[0].ksSignificant).toBe(false);
    expect(
      featureDrift({ per_feature_psi: { a: 0.1 }, ks_significant_features: "not-an-array" })
        .features[0].ksSignificant,
    ).toBe(false);
  });
});

describe("psiBarPercent", () => {
  it("scales to 2x critical and clamps", () => {
    expect(psiBarPercent(0.25)).toBe(50);
    expect(psiBarPercent(5)).toBe(100);
    expect(psiBarPercent(0)).toBe(2);
  });
});

describe("windowCounts", () => {
  it("reads sample counts defensively", () => {
    expect(windowCounts({ n_recent: 40, n_baseline: 100 })).toEqual({ recent: 40, baseline: 100 });
    expect(windowCounts({ n_recent: "x" })).toEqual({ recent: null, baseline: null });
    expect(windowCounts(undefined)).toEqual({ recent: null, baseline: null });
  });
});
