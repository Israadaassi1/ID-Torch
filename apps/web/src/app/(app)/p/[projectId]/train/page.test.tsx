// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { WsEnvelope } from "@/lib/ws";

const handlers = vi.hoisted(() => [] as ((envelope: WsEnvelope) => void)[]);

vi.mock("next/navigation", () => ({
  useParams: () => ({ projectId: "p1" }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/ws", () => ({
  studioSocket: {
    subscribe: (_channel: string, handler: (envelope: WsEnvelope) => void) => {
      handlers.push(handler);
      return () => {};
    },
  },
}));
vi.mock("@/lib/api/client", () => {
  const run = { id: "r1", name: "Run one", status: "running", config: {} };
  return {
    api: {
      GET: async (path: string) => {
        if (path.endsWith("/runs")) return { data: [run] };
        if (path.endsWith("/{run_id}")) return { data: run };
        if (path.endsWith("/logs")) return { data: { lines: [{ seq: 1, line: "first line" }], last_seq: 1 } };
        return { data: [] };
      },
      POST: vi.fn(),
    },
    errorMessage: (e: unknown) => String(e),
  };
});

import TrainPage from "./page";

const scrollIntoView = vi.fn();
beforeEach(() => {
  handlers.length = 0;
  scrollIntoView.mockClear();
  Element.prototype.scrollIntoView = scrollIntoView;
  // jsdom does no layout: give every element a scrollable height.
  vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(1000);
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(200);
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function log(seq: number, line: string) {
  act(() => {
    for (const handler of handlers) {
      handler({ event: "run.log", data: { run_id: "r1", seq, line } } as unknown as WsEnvelope);
    }
  });
}

describe("train page log box", () => {
  it("scrolls only itself, and follows new lines only from its bottom", async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <TrainPage />
      </QueryClientProvider>,
    );
    const box = (await screen.findByText("first line")).parentElement!;
    expect(box.scrollTop).toBe(1000);

    box.scrollTop = 100; // the reader scrolls up
    fireEvent.scroll(box);
    log(2, "second line");
    expect(screen.getByText("second line")).toBeTruthy();
    expect(box.scrollTop).toBe(100);

    box.scrollTop = 800; // back at the bottom
    fireEvent.scroll(box);
    log(3, "third line");
    expect(box.scrollTop).toBe(1000);

    expect(scrollIntoView).not.toHaveBeenCalled();
  });
});
