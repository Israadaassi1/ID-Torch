import { describe, expect, it } from "vitest";

import {
  clampStepIndex,
  hasSeenTour,
  markTourSeen,
  TOUR_STEPS,
  tourStorageKey,
  type TourStorage,
} from "./tour";

function memoryStorage(): TourStorage {
  const map = new Map<string, string>();
  return {
    getItem: (k) => map.get(k) ?? null,
    setItem: (k, v) => void map.set(k, v),
  };
}

describe("tourStorageKey", () => {
  it("namespaces by user so one person's seen state can't leak to another", () => {
    expect(tourStorageKey("u1")).not.toBe(tourStorageKey("u2"));
    expect(tourStorageKey("u1")).toBe(tourStorageKey("u1"));
  });
});

describe("hasSeenTour / markTourSeen", () => {
  it("is unseen until marked, then stays seen for that user only", () => {
    const storage = memoryStorage();
    expect(hasSeenTour("u1", storage)).toBe(false);
    markTourSeen("u1", storage);
    expect(hasSeenTour("u1", storage)).toBe(true);
    expect(hasSeenTour("u2", storage)).toBe(false);
  });

  it("treats a throwing storage as unseen and swallows write failures", () => {
    const broken: TourStorage = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    };
    expect(hasSeenTour("u1", broken)).toBe(false);
    expect(() => markTourSeen("u1", broken)).not.toThrow();
  });
});

describe("clampStepIndex", () => {
  it("keeps the index within [0, length - 1]", () => {
    expect(clampStepIndex(-3, 5)).toBe(0);
    expect(clampStepIndex(2, 5)).toBe(2);
    expect(clampStepIndex(99, 5)).toBe(4);
  });

  it("returns 0 for an empty step list rather than a negative index", () => {
    expect(clampStepIndex(3, 0)).toBe(0);
  });
});

describe("TOUR_STEPS", () => {
  it("has unique ids matching the data-tour targets the shell renders", () => {
    const ids = TOUR_STEPS.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toEqual(["switcher", "rail", "palette", "agent", "learn"]);
  });
});
