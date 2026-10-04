import { describe, expect, it } from "vitest";

import { describeSettingsChange } from "./settings-history";

describe("describeSettingsChange", () => {
  it("describes a single enabled toggle", () => {
    expect(describeSettingsChange({ auto_approve_agent: true })).toBe(
      "enabled Auto-approve agent plans",
    );
  });

  it("describes a single disabled toggle", () => {
    expect(describeSettingsChange({ require_prod_approval: false })).toBe(
      "disabled Require approval for production",
    );
  });

  it("joins multiple changes from the same entry", () => {
    expect(
      describeSettingsChange({ auto_approve_agent: true, require_prod_approval: false }),
    ).toBe("enabled Auto-approve agent plans, disabled Require approval for production");
  });

  it("falls back to the raw key for an unrecognized setting", () => {
    expect(describeSettingsChange({ some_future_setting: true })).toBe(
      "enabled some_future_setting",
    );
  });

  it("handles no changes", () => {
    expect(describeSettingsChange({})).toBe("no changes");
  });
});
