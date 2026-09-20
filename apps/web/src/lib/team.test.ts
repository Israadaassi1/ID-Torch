import { describe, expect, it } from "vitest";

import { assignableRoles, canManageMember, inviteLink, loginHref, safeNextPath } from "./team";

describe("assignableRoles", () => {
  it("lets the owner grant admin but nobody grant owner", () => {
    expect(assignableRoles("owner")).toEqual(["viewer", "editor", "admin"]);
    expect(assignableRoles("owner")).not.toContain("owner");
  });
  it("lets admins grant only viewer/editor, and others nothing", () => {
    expect(assignableRoles("admin")).toEqual(["viewer", "editor"]);
    expect(assignableRoles("editor")).toEqual([]);
    expect(assignableRoles("viewer")).toEqual([]);
  });
});

describe("canManageMember", () => {
  it("never allows managing the owner", () => {
    for (const actor of ["viewer", "editor", "admin", "owner"] as const) {
      expect(canManageMember(actor, "owner")).toBe(false);
    }
  });
  it("only the owner manages admins", () => {
    expect(canManageMember("owner", "admin")).toBe(true);
    expect(canManageMember("admin", "admin")).toBe(false);
  });
  it("admins manage editors and viewers; editors and viewers manage no one", () => {
    expect(canManageMember("admin", "editor")).toBe(true);
    expect(canManageMember("admin", "viewer")).toBe(true);
    expect(canManageMember("editor", "viewer")).toBe(false);
    expect(canManageMember("viewer", "viewer")).toBe(false);
  });
});

describe("inviteLink", () => {
  it("builds a link and encodes the token", () => {
    expect(inviteLink("https://studio.example", "inv_abc-123")).toBe(
      "https://studio.example/invite/inv_abc-123",
    );
    expect(inviteLink("http://localhost:3000", "a/b")).toBe("http://localhost:3000/invite/a%2Fb");
  });
});

describe("safeNextPath", () => {
  it("keeps same-origin paths, including query strings", () => {
    expect(safeNextPath("/invite/inv_x")).toBe("/invite/inv_x");
    expect(safeNextPath("/p/1/data?tab=a")).toBe("/p/1/data?tab=a");
  });
  it("rejects open-redirect shapes", () => {
    expect(safeNextPath("https://evil.example")).toBe("/");
    expect(safeNextPath("//evil.example")).toBe("/");
    expect(safeNextPath("/\\evil.example")).toBe("/");
    expect(safeNextPath("javascript:alert(1)")).toBe("/");
    expect(safeNextPath("/ok\r\nSet-Cookie: x")).toBe("/");
    expect(safeNextPath("")).toBe("/");
    expect(safeNextPath(null)).toBe("/");
  });
});

describe("loginHref", () => {
  it("omits next for the home page and encodes it otherwise", () => {
    expect(loginHref("/")).toBe("/login");
    expect(loginHref("/invite/inv_x")).toBe("/login?next=%2Finvite%2Finv_x");
  });
});
