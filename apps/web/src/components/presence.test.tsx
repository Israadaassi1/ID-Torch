// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { GET: (...a: unknown[]) => get(...a) },
}));
// Subscribing keeps our own socket alive; the test only needs it to not throw.
const subscribe = vi.fn<(...a: unknown[]) => () => void>(() => () => {});
vi.mock("@/lib/ws", () => ({ studioSocket: { subscribe: (...a: unknown[]) => subscribe(...a) } }));

import { PresenceDots } from "@/components/presence";

function renderDots() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <PresenceDots projectId="p1" />
    </QueryClientProvider>,
  );
}

function people(n: number) {
  return Array.from({ length: n }, (_, i) => ({ id: `u${i}`, name: `User${i}` }));
}

beforeEach(() => {
  get.mockReset();
  subscribe.mockClear();
});
afterEach(cleanup);

describe("PresenceDots", () => {
  it("subscribes to the project channel to mark the user present", async () => {
    get.mockResolvedValue({ data: [] });
    renderDots();
    expect(subscribe).toHaveBeenCalledWith("project:p1", expect.any(Function));
  });

  it("renders initials for each present teammate", async () => {
    get.mockResolvedValue({
      data: [
        { id: "u1", name: "Ada Lovelace" },
        { id: "u2", name: "Grace" },
      ],
    });
    renderDots();

    expect(await screen.findByText("AL")).toBeTruthy(); // two-word → first letters
    expect(screen.getByText("G")).toBeTruthy(); // single word → first letter
  });

  it("caps at five dots and shows an overflow chip", async () => {
    get.mockResolvedValue({ data: people(7) });
    renderDots();

    expect(await screen.findByText("+2")).toBeTruthy();
  });

  it("renders nothing when nobody is present", async () => {
    get.mockResolvedValue({ data: [] });
    const { container } = renderDots();
    // Give the query a tick to settle, then assert an empty render.
    await vi.waitFor(() => expect(get).toHaveBeenCalled());
    expect(container.querySelector("span")).toBeNull();
  });

  it("shows the section a teammate is viewing in the dot's title (FR-16.6)", async () => {
    get.mockResolvedValue({ data: [{ id: "u1", name: "Ada Lovelace", section: "Models" }] });
    renderDots();

    const dot = await screen.findByText("AL");
    expect(dot.title).toBe("Ada Lovelace — Models");
  });

  it("falls back to just the name when no section is reported", async () => {
    get.mockResolvedValue({ data: [{ id: "u1", name: "Ada Lovelace", section: null }] });
    renderDots();

    const dot = await screen.findByText("AL");
    expect(dot.title).toBe("Ada Lovelace");
  });
});
