// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const db = vi.hoisted(() => ({ status: "starting" }));
const handlers = vi.hoisted(() => [] as ((envelope: { event: string; data: object }) => void)[]);

vi.mock("next/navigation", () => ({ useParams: () => ({ projectId: "p1" }) }));
vi.mock("@/lib/ws", () => ({
  studioSocket: {
    subscribe: (_channel: string, handler: (typeof handlers)[number]) => {
      handlers.push(handler);
      return () => {};
    },
  },
}));
const run = () => ({ id: "r1", name: "Run one", status: db.status, config: {}, best_metric: null });
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async () => ({ data: [run()] }),
    POST: async () => ({ data: { runs: [run()] } }),
  },
  errorMessage: (e: unknown) => String(e),
}));

import ExperimentsPage from "./page";

beforeEach(() => {
  db.status = "starting";
  handlers.length = 0;
});
afterEach(cleanup);

function renderPage() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ExperimentsPage />
    </QueryClientProvider>,
  );
}
const finish = () => {
  db.status = "succeeded";
  act(() => handlers.forEach((h) => h({ event: "run.status", data: { run_id: "r1" } })));
};

describe("runs page", () => {
  it("refreshes when a run changes status", async () => {
    renderPage();
    await screen.findByText("starting");
    finish();
    expect(await screen.findByText("succeeded")).toBeTruthy();
  });

  it("keeps search results current too", async () => {
    renderPage();
    await screen.findByText("starting");
    fireEvent.change(screen.getByPlaceholderText(/plain English/), { target: { value: "all" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    await screen.findByRole("button", { name: "Clear" });
    finish();
    expect(await screen.findByText("succeeded")).toBeTruthy();
  });
});
