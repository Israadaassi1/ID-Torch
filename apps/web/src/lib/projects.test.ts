import { describe, expect, it } from "vitest";

import {
  canDeleteProject,
  canEditProject,
  confirmMatches,
  projectChanges,
  splitProjects,
} from "./projects";

describe("permissions", () => {
  it("lets admins edit but only the owner delete", () => {
    expect(canEditProject("owner")).toBe(true);
    expect(canEditProject("admin")).toBe(true);
    expect(canEditProject("editor")).toBe(false);
    expect(canEditProject("viewer")).toBe(false);
    expect(canDeleteProject("owner")).toBe(true);
    expect(canDeleteProject("admin")).toBe(false);
  });
});

describe("confirmMatches", () => {
  it("requires the exact name, case-sensitive and untrimmed", () => {
    expect(confirmMatches("Vision demo", "Vision demo")).toBe(true);
    expect(confirmMatches("vision demo", "Vision demo")).toBe(false);
    expect(confirmMatches("Vision demo ", "Vision demo")).toBe(false);
    expect(confirmMatches("", "Vision demo")).toBe(false);
  });
});

describe("splitProjects", () => {
  it("separates archived from active, preserving order", () => {
    const { active, archived } = splitProjects([
      { id: "a", archived_at: null },
      { id: "b", archived_at: "2026-01-01" },
      { id: "c", archived_at: null },
    ]);
    expect(active.map((p) => p.id)).toEqual(["a", "c"]);
    expect(archived.map((p) => p.id)).toEqual(["b"]);
  });
});

describe("projectChanges", () => {
  const current = { name: "Vision demo", description: null };
  it("returns only what changed", () => {
    expect(projectChanges(current, { name: "Vision demo", description: "" })).toEqual({});
    expect(projectChanges(current, { name: "  New name ", description: "" })).toEqual({
      name: "New name",
    });
    expect(projectChanges(current, { name: "Vision demo", description: "hi" })).toEqual({
      description: "hi",
    });
  });
  it("treats a null description as empty", () => {
    expect(projectChanges({ name: "x", description: null }, { name: "x", description: "" })).toEqual({});
  });
  it("can clear an existing description", () => {
    expect(projectChanges({ name: "x", description: "old" }, { name: "x", description: "" })).toEqual({
      description: "",
    });
  });
  it("rejects a blank name", () => {
    expect(projectChanges(current, { name: "   ", description: "" })).toBeNull();
  });
});
