// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  BLANK_TITLE,
  conversationLabel,
  isBlank,
  loadSelectedConversation,
  pickConversation,
  saveSelectedConversation,
} from "./conversations";

const c = (id: string, title = "t") => ({ id, title, updated_at: "2026-01-01" });

describe("pickConversation", () => {
  const list = [c("new"), c("old")];
  it("prefers the remembered conversation", () => {
    expect(pickConversation(list, "old")?.id).toBe("old");
  });
  it("falls back to the newest when nothing or something stale is remembered", () => {
    expect(pickConversation(list, null)?.id).toBe("new");
    expect(pickConversation(list, "deleted")?.id).toBe("new");
  });
  it("returns null for an empty list", () => {
    expect(pickConversation([], "x")).toBeNull();
  });
});

describe("isBlank / conversationLabel", () => {
  it("recognises the server's placeholder title", () => {
    expect(isBlank({ title: BLANK_TITLE })).toBe(true);
    expect(isBlank({ title: "Build a CNN" })).toBe(false);
  });
  it("truncates long titles and defaults empty ones", () => {
    expect(conversationLabel({ title: "Short" })).toBe("Short");
    const long = conversationLabel({ title: "x".repeat(100) }, 10);
    expect(long).toHaveLength(10);
    expect(long.endsWith("…")).toBe(true);
    expect(conversationLabel({ title: "   " })).toBe(BLANK_TITLE);
  });
});

describe("selection storage", () => {
  afterEach(() => {
    sessionStorage.clear();
    vi.restoreAllMocks();
  });
  it("round-trips per project", () => {
    saveSelectedConversation("p1", "c1");
    saveSelectedConversation("p2", "c9");
    expect(loadSelectedConversation("p1")).toBe("c1");
    expect(loadSelectedConversation("p2")).toBe("c9");
    expect(loadSelectedConversation("p3")).toBeNull();
  });
  it("degrades quietly when storage throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(loadSelectedConversation("p1")).toBeNull();
    expect(() => saveSelectedConversation("p1", "c1")).not.toThrow();
  });
});
