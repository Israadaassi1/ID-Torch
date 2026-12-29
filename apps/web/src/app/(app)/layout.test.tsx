// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const nav = vi.hoisted(() => ({ pathname: "/p/p1/data" }));
const subscribe = vi.hoisted(() => vi.fn<(channel: string, handler: unknown) => () => void>(() => () => {}));

vi.mock("next/navigation", () => ({
  usePathname: () => nav.pathname,
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
}));
vi.mock("@/lib/ws", () => ({ studioSocket: { subscribe, setSection: vi.fn() } }));
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => ({
      data: path.endsWith("/conversations")
        ? [{ id: "c1", title: "First", created_at: "2026-01-01T00:00:00Z" }]
        : path.endsWith("/{project_id}")
          ? { name: "Demo" }
          : [],
    }),
    POST: vi.fn(async () => ({ data: { status: "completed" } })),
  },
  errorMessage: (e: unknown) => String(e),
}));
vi.mock("@/lib/auth-store", () => ({
  useAuth: Object.assign(
    () => ({ user: null, refreshToken: "t", logout: vi.fn(), setUser: vi.fn() }),
    { persist: { onFinishHydration: () => () => {}, hasHydrated: () => true } },
  ),
}));

import AppLayout from "./layout";
import { useAgentInbox } from "@/lib/agent-inbox";
import { useConnection } from "@/lib/connection";

let phone = true;
const mediaListeners = new Set<() => void>();

beforeEach(() => {
  phone = true;
  nav.pathname = "/p/p1/data";
  subscribe.mockClear();
  useAgentInbox.setState({ panelOpen: true, prompt: null });
  window.matchMedia = () =>
    ({
      get matches() {
        return phone;
      },
      addEventListener: (_: string, fn: () => void) => mediaListeners.add(fn),
      removeEventListener: (_: string, fn: () => void) => mediaListeners.delete(fn),
    }) as unknown as MediaQueryList;
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(() => {
  cleanup();
  mediaListeners.clear();
});

const client = () => new QueryClient({ defaultOptions: { queries: { retry: false } } });
function renderShell() {
  const queries = client();
  const tree = () => (
    <QueryClientProvider client={queries}>
      <AppLayout>
        <p>page</p>
      </AppLayout>
    </QueryClientProvider>
  );
  const view = render(tree());
  return { ...view, navigate: (to: string) => ((nav.pathname = to), view.rerender(tree())) };
}

const panel = () => document.querySelector("aside")!;
const openButton = () => screen.getByRole("button", { name: "Ask AI, open panel" });
const background = () => ["header", "nav", "main"].map((tag) => document.querySelector(tag)!);
const isInert = () => background().map((el) => el.hasAttribute("inert"));

describe("app shell AI panel below lg", () => {
  it("is closed by default", () => {
    renderShell();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(panel().className).toContain("max-lg:hidden");
    expect(openButton().getAttribute("aria-expanded")).toBe("false");
    expect(isInert()).toEqual([false, false, false]);
  });

  it("opens as a dialog, takes focus, and gives it back on close", () => {
    renderShell();
    fireEvent.click(openButton());
    const close = screen.getByRole("button", { name: "Close AI panel" });
    expect(screen.getByRole("dialog", { name: "AI panel" })).toBe(panel());
    expect(panel().className).toContain("max-lg:flex");
    expect(document.activeElement).toBe(close);
    expect(isInert()).toEqual([true, true, true]);

    fireEvent.click(close);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(isInert()).toEqual([false, false, false]);
    expect(document.activeElement).toBe(openButton());
  });

  it("closes on Escape without changing the desktop choice", () => {
    renderShell();
    fireEvent.click(openButton());
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(openButton());
    expect(useAgentInbox.getState().panelOpen).toBe(true);
  });

  it("keeps the draft and a single subscription across close and reopen", async () => {
    renderShell();
    fireEvent.click(openButton());
    await screen.findByRole("option");
    const box = screen.getByPlaceholderText(/Ask the AI/) as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "half typed" } });

    fireEvent.click(screen.getByRole("button", { name: "Close AI panel" }));
    fireEvent.click(openButton());

    expect(screen.getByPlaceholderText(/Ask the AI/)).toBe(box);
    expect(box.value).toBe("half typed");
    expect(subscribe.mock.calls.filter((c) => c[0] === "conv:c1")).toHaveLength(1);
  });

  it("opens when a prompt is handed to the AI, and closes on navigation", () => {
    const { navigate } = renderShell();
    act(() => useAgentInbox.getState().ask("build a cnn"));
    expect(screen.getByRole("dialog")).toBeTruthy();
    navigate("/p/p1/train");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(document.querySelector("main"));
  });
});

describe("app shell scrolling", () => {
  it("is one clipped window-high box, and scrolls only the message list", async () => {
    phone = false;
    vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(900);
    const { container } = renderShell();
    await screen.findByRole("option");

    const shell = container.firstElementChild!;
    expect(container.children).toHaveLength(1);
    expect(shell.className).toContain("h-screen");
    expect(shell.className).toContain("overflow-clip");
    // Absolute `sr-only` text must stay inside main's own scroll.
    expect(document.querySelector("main")!.className).toContain("relative");

    const list = panel().querySelector(".overflow-y-auto")!;
    expect(list.scrollTop).toBe(900);
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled();
    vi.restoreAllMocks();
  });
});

describe("app shell AI panel at lg and wider", () => {
  beforeEach(() => {
    phone = false;
  });

  it("is docked open by default and toggles the stored choice", () => {
    renderShell();
    expect(panel().className).toContain("lg:flex");
    expect(screen.queryByRole("dialog")).toBeNull();
    const toggle = screen.getByTitle("Toggle AI panel");
    expect(toggle.hasAttribute("aria-label")).toBe(false);

    fireEvent.click(toggle);
    expect(useAgentInbox.getState().panelOpen).toBe(false);
    expect(panel().className).toContain("lg:hidden");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(isInert()).toEqual([false, false, false]);
  });

  it("drops the overlay when the window widens", () => {
    phone = true;
    renderShell();
    fireEvent.click(openButton());
    act(() => {
      phone = false;
      mediaListeners.forEach((fn) => fn());
    });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(isInert()).toEqual([false, false, false]);
  });
});

describe("app shell connection trouble", () => {
  afterEach(() => useConnection.setState({ down: null }));

  it("says the server can't be reached", () => {
    useConnection.setState({ down: { reason: "Can't reach the server.", retryAt: 0 } });
    renderShell();
    expect(screen.getByRole("alert").textContent).toContain("Can't reach the server.");
  });
});
