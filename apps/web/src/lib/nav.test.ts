import { describe, expect, it } from "vitest";

import { projectIdFromPath, sectionFromPath } from "./nav";

describe("sectionFromPath", () => {
  it("maps a project section segment to its rail label (FR-16.6)", () => {
    expect(sectionFromPath("/p/abc123/models")).toBe("Models");
    expect(sectionFromPath("/p/abc123/deploy")).toBe("Deploy");
    expect(sectionFromPath("/p/abc123/experiments")).toBe("Runs");
  });

  it("matches only the first segment after the project id", () => {
    expect(sectionFromPath("/p/abc123/models/some-deep-path")).toBe("Models");
  });

  it("is null outside a project", () => {
    expect(sectionFromPath("/")).toBeNull();
    expect(sectionFromPath("/login")).toBeNull();
  });

  it("is null on a project's own overview page (no section segment)", () => {
    expect(sectionFromPath("/p/abc123")).toBeNull();
  });

  it("is null for an unrecognized segment", () => {
    expect(sectionFromPath("/p/abc123/not-a-real-section")).toBeNull();
  });
});

describe("projectIdFromPath (regression)", () => {
  it("still extracts the project id unaffected by the new helper", () => {
    expect(projectIdFromPath("/p/abc123/models")).toBe("abc123");
  });
});
