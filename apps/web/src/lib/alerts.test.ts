import { describe, expect, it } from "vitest";

import { summarizeAlerts } from "./alerts";

describe("summarizeAlerts", () => {
  it("returns null when nothing is open", () => {
    expect(summarizeAlerts([])).toBeNull();
  });

  it("counts alerts and describes them", () => {
    const badge = summarizeAlerts([{ severity: "info" }])!;
    expect(badge.count).toBe(1);
    expect(badge.label).toBe("1");
    expect(badge.description).toBe("1 open alert");
    expect(badge.tone).toBe("info");
  });

  it("takes the most severe tone and calls out critical ones", () => {
    expect(summarizeAlerts([{ severity: "info" }, { severity: "warning" }])!.tone).toBe("warning");
    const badge = summarizeAlerts([{ severity: "warning" }, { severity: "critical" }, { severity: "critical" }])!;
    expect(badge.tone).toBe("danger");
    expect(badge.description).toBe("3 open alerts, 2 critical");
  });

  it("caps the visible label at 9+", () => {
    const many = Array.from({ length: 12 }, () => ({ severity: "info" }));
    const badge = summarizeAlerts(many)!;
    expect(badge.label).toBe("9+");
    expect(badge.count).toBe(12);
  });

  it("treats unknown severities as informational", () => {
    expect(summarizeAlerts([{ severity: "mystery" }])!.tone).toBe("info");
  });
});
