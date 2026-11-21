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

  it("describes setting an AI token quota", () => {
    expect(describeSettingsChange({ quota_ai_tokens_per_day: 100_000 })).toBe(
      "set AI token quota/day to 100,000",
    );
  });

  it("describes setting a storage quota in GB", () => {
    expect(describeSettingsChange({ quota_storage_bytes: 5 * 1024 ** 3 })).toBe(
      "set Storage quota to 5.0 GB",
    );
  });

  it("describes setting a storage quota under 1 GB in MB", () => {
    expect(describeSettingsChange({ quota_storage_bytes: 200 * 1024 ** 2 })).toBe(
      "set Storage quota to 200 MB",
    );
  });

  it("describes clearing a quota back to unlimited", () => {
    expect(describeSettingsChange({ quota_training_minutes_per_day: null })).toBe(
      "cleared Training-time quota/day (now unlimited)",
    );
  });
});
