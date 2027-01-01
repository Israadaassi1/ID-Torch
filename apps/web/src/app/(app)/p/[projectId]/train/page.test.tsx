// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { WsEnvelope } from "@/lib/ws";

const handlers = vi.hoisted(() => [] as ((envelope: WsEnvelope) => void)[]);
const run = vi.hoisted(() => ({
  id: "r1",
  name: "Run one",
  status: "running",
  config: {},
  failure: null as { exit_code: string | number; tail: string[] } | null,
}));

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
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => {
      if (path.endsWith("/runs")) return { data: [run] };
      if (path.endsWith("/{run_id}")) return { data: run };
      if (path.endsWith("/logs")) return { data: { lines: [{ seq: 1, line: "first line" }], last_seq: 1 } };
      if (path.endsWith("/diagnosis")) return { response: { status: 404 } };
      return { data: [] };
    },
    POST: vi.fn(),
  },
  errorMessage: (e: unknown) => String(e),
}));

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
  Object.assign(run, { status: "running", failure: null });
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

describe("train page live progress", () => {
  it("shows a run.progress event of the open run only", async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <TrainPage />
      </QueryClientProvider>,
    );
    await screen.findByText("first line");
    const progress = (run_id: string, step: number) =>
      act(() => {
        for (const handler of handlers) {
          handler({
            event: "run.progress",
            data: { run_id, epoch: 1, step, steps: 9, loss: 1, samples_per_second: 2, eta_seconds: 3 },
          } as unknown as WsEnvelope);
        }
      });

    progress("r1", 4);
    progress("other", 7);

    expect(screen.getByText("epoch 1: step 4 / 9")).toBeTruthy();
    expect(screen.queryByText(/step 7/)).toBeNull();
  });
});

describe("train page failed run", () => {
  it.each([
    ["time_limit", false],
    ["sandbox_unavailable", false],
    ["pretrained_unavailable", false],
    [1, true],
  ])("with exit code %s waits for a diagnosis: %s", async (exit_code, waits) => {
    Object.assign(run, { status: "failed", failure: { exit_code, tail: ["why it failed"] } });
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <TrainPage />
      </QueryClientProvider>,
    );
    await screen.findByText("why it failed");
    await act(async () => new Promise((resolve) => setTimeout(resolve, 20)));

    expect(screen.queryByText(/analysing this failure/) !== null).toBe(waits);
  });
});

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
