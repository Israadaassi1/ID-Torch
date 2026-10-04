import { describe, expect, it } from "vitest";

import {
  clampIndex,
  filterItems,
  isPaletteShortcut,
  matchScore,
  moveIndex,
  type PaletteItem,
} from "./palette";

const item = (id: string, label: string, group: PaletteItem["group"], keywords?: string): PaletteItem => ({
  id,
  label,
  group,
  keywords,
  run: () => {},
});

describe("matchScore", () => {
  it("ranks prefix > word start > substring > subsequence > none", () => {
    const prefix = matchScore("dat", "Data");
    const wordStart = matchScore("dat", "Open dataset");
    const substring = matchScore("ata", "Data");
    const subsequence = matchScore("dta", "Data");
    expect(prefix).toBeGreaterThan(wordStart);
    expect(wordStart).toBeGreaterThan(substring);
    expect(substring).toBeGreaterThan(subsequence);
    expect(subsequence).toBeGreaterThan(0);
    expect(matchScore("xyz", "Data")).toBe(-1);
  });
  it("is case-insensitive and treats an empty query as a match", () => {
    expect(matchScore("DATA", "data")).toBeGreaterThan(0);
    expect(matchScore("  ", "anything")).toBe(0);
  });
  it("prefers shorter text on equal match type", () => {
    expect(matchScore("data", "Data")).toBeGreaterThan(matchScore("data", "Database migration"));
  });
  it("requires subsequence characters in order", () => {
    expect(matchScore("atd", "Data")).toBe(-1);
  });
});

describe("filterItems", () => {
  const items = [
    item("home", "Home", "Navigate"),
    item("data", "Data", "Navigate"),
    item("train", "Train", "Navigate", "start training run"),
    item("p1", "Open Vision demo", "Projects"),
    item("learn", "Toggle learning mode", "Actions"),
  ];

  it("keeps group order for an empty query", () => {
    expect(filterItems(items, "").map((i) => i.id)).toEqual(["home", "data", "train", "p1", "learn"]);
  });
  it("ranks by score and drops non-matches", () => {
    expect(filterItems(items, "dat").map((i) => i.id)).toEqual(["data"]);
    expect(filterItems(items, "zzz")).toEqual([]);
  });
  it("matches hidden keywords, ranked below label matches", () => {
    const ids = filterItems(items, "training").map((i) => i.id);
    expect(ids).toContain("train");
    expect(ids[0]).toBe("train");
  });
  it("does not mutate its input", () => {
    const copy = [...items];
    filterItems(items, "o");
    expect(items).toEqual(copy);
  });
});

describe("moveIndex / clampIndex", () => {
  it("wraps in both directions", () => {
    expect(moveIndex(0, -1, 4)).toBe(3);
    expect(moveIndex(3, 1, 4)).toBe(0);
    expect(moveIndex(1, 1, 4)).toBe(2);
  });
  it("is safe on an empty list", () => {
    expect(moveIndex(0, 1, 0)).toBe(0);
    expect(clampIndex(5, 0)).toBe(0);
  });
  it("clamps into range", () => {
    expect(clampIndex(9, 3)).toBe(2);
    expect(clampIndex(-1, 3)).toBe(0);
  });
});

describe("isPaletteShortcut", () => {
  const base = { key: "k", metaKey: false, ctrlKey: false, altKey: false, shiftKey: false };
  it("accepts Ctrl+K and Cmd+K", () => {
    expect(isPaletteShortcut({ ...base, ctrlKey: true })).toBe(true);
    expect(isPaletteShortcut({ ...base, metaKey: true, key: "K" })).toBe(true);
  });
  it("ignores bare K and modified variants", () => {
    expect(isPaletteShortcut(base)).toBe(false);
    expect(isPaletteShortcut({ ...base, ctrlKey: true, shiftKey: true })).toBe(false);
    expect(isPaletteShortcut({ ...base, ctrlKey: true, altKey: true })).toBe(false);
    expect(isPaletteShortcut({ ...base, ctrlKey: true, key: "j" })).toBe(false);
  });
});
