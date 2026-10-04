/** First-run onboarding tour (docs/11-remaining-roadmap.md R8.5, NFR-5). Kept
 * free of React: step data, seen-state storage and index math are all pure so
 * they're easy to test; the `Tour` component only positions and renders them.
 *
 * Each step points at an element carrying `data-tour="<id>"` in the app shell. */
export type TourStep = {
  id: string;
  title: string;
  body: string;
  /** Preferred side of the target to place the popover on; the component
   * flips this when there isn't room. */
  placement: "bottom" | "right";
};

export const TOUR_STEPS: readonly TourStep[] = [
  {
    id: "switcher",
    title: "Your project",
    body: "This is the project you're working in. Click its name any time to switch to another.",
    placement: "bottom",
  },
  {
    id: "rail",
    title: "Workspace sections",
    body: "Data, Models, Train, Runs, Tune, Deploy and Docs — everything for this project lives behind these icons.",
    placement: "right",
  },
  {
    id: "palette",
    title: "Go anywhere, fast",
    body: "Press Ctrl K (⌘K on a Mac) to jump to a section, run a command, or search — from any screen.",
    placement: "bottom",
  },
  {
    id: "agent",
    title: "The AI engineer",
    body: "Describe what you want in plain language. The AI proposes a step-by-step plan, and nothing runs until you approve it.",
    placement: "bottom",
  },
  {
    id: "learn",
    title: "Learning mode",
    body: "Turn this on for inline explanations of the layers and concepts you're building — off by default for a quieter view.",
    placement: "bottom",
  },
] as const;

/** Storage is namespaced per user so a shared browser profile (or the E2E
 * mock, which swaps users) doesn't leak one person's "seen" state to another. */
export function tourStorageKey(userId: string): string {
  return `studio-tour-seen:${userId}`;
}

export interface TourStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export function hasSeenTour(userId: string, storage: TourStorage): boolean {
  try {
    return storage.getItem(tourStorageKey(userId)) === "1";
  } catch {
    // Private browsing / blocked storage: treat as unseen rather than throw.
    return false;
  }
}

export function markTourSeen(userId: string, storage: TourStorage): void {
  try {
    storage.setItem(tourStorageKey(userId), "1");
  } catch {
    // Storage may be unavailable; the tour simply replays next time.
  }
}

/** Clamp a step index into range, so a resize or a step becoming unavailable
 * mid-tour can't leave the tour pointing past the end. */
export function clampStepIndex(index: number, length: number): number {
  if (length <= 0) return 0;
  return Math.min(Math.max(index, 0), length - 1);
}
