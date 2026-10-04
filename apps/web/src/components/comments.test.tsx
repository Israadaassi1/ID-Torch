// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Mock the typed API client — the component only uses api.GET / api.POST.
const get = vi.fn();
const post = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { GET: (...a: unknown[]) => get(...a), POST: (...a: unknown[]) => post(...a) },
  errorMessage: (e: unknown) => String(e),
}));

import { CommentsThread } from "@/components/comments";

function renderThread() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <CommentsThread projectId="p1" targetType="run" targetId="r1" />
    </QueryClientProvider>,
  );
}

const ROOT = {
  id: "c1",
  author_name: "Ada",
  body_md: "Why did loss spike?",
  parent_id: null,
  resolved_at: null,
  created_at: "2026-01-01T00:00:00Z",
};
const REPLY = {
  id: "c2",
  author_name: "Bru",
  body_md: "High learning rate.",
  parent_id: "c1",
  resolved_at: null,
  created_at: "2026-01-01T00:01:00Z",
};

beforeEach(() => {
  get.mockReset();
  post.mockReset();
});
afterEach(cleanup);

describe("CommentsThread", () => {
  it("renders a threaded comment with its reply and the count", async () => {
    get.mockResolvedValue({ data: [ROOT, REPLY] });
    renderThread();

    expect(await screen.findByText("Why did loss spike?")).toBeTruthy();
    expect(screen.getByText("High learning rate.")).toBeTruthy();
    expect(screen.getByText("Ada")).toBeTruthy();
    expect(screen.getByText("Bru")).toBeTruthy();
    // Header shows the total (root + reply).
    expect(screen.getByText(/Discussion \(2\)/)).toBeTruthy();
  });

  it("summarizes the thread and shows the AI summary + action items", async () => {
    get.mockResolvedValue({ data: [ROOT, REPLY] });
    post.mockResolvedValue({
      data: {
        summary_md: "Loss spiked from a high learning rate.",
        action_items: ["Lower LR to 1e-4", "Re-run training"],
      },
    });
    renderThread();

    fireEvent.click(await screen.findByText(/Summarize/));

    expect(await screen.findByText(/Loss spiked from a high learning rate\./)).toBeTruthy();
    expect(screen.getByText("Lower LR to 1e-4")).toBeTruthy();
    expect(screen.getByText("Re-run training")).toBeTruthy();
    // The summarize endpoint was called with the target in the query.
    expect(post).toHaveBeenCalledWith(
      "/api/v1/projects/{project_id}/comments/summarize",
      expect.objectContaining({
        params: expect.objectContaining({
          query: { target_type: "run", target_id: "r1" },
        }),
      }),
    );
  });

  it("posts a new top-level comment", async () => {
    get.mockResolvedValue({ data: [] });
    post.mockResolvedValue({ data: {} });
    renderThread();

    const input = await screen.findByPlaceholderText("Add a comment…");
    fireEvent.change(input, { target: { value: "First!" } });
    // Submit the form directly — clicking a submit button doesn't reliably
    // dispatch the submit event in jsdom.
    fireEvent.submit(input.closest("form")!);

    // The mutation calls api.POST asynchronously.
    await vi.waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        "/api/v1/projects/{project_id}/comments",
        expect.objectContaining({
          body: expect.objectContaining({ body_md: "First!", parent_id: null }),
        }),
      ),
    );
  });
});

describe("CommentsThread with an anchor (R7.6 line-anchored code comments)", () => {
  const LINE_12_ROOT = {
    id: "a1",
    author_name: "Ada",
    body_md: "Off-by-one here?",
    parent_id: null,
    resolved_at: null,
    created_at: "2026-01-01T00:00:00Z",
    anchor: { file: "model.py", line: 12 },
  };
  const LINE_12_REPLY = {
    id: "a2",
    author_name: "Bru",
    body_md: "Fixed in the next version.",
    parent_id: "a1",
    resolved_at: null,
    created_at: "2026-01-01T00:01:00Z",
    anchor: null,
  };
  const LINE_40_ROOT = {
    id: "a3",
    author_name: "Ada",
    body_md: "Unrelated, different line.",
    parent_id: null,
    resolved_at: null,
    created_at: "2026-01-01T00:02:00Z",
    anchor: { file: "model.py", line: 40 },
  };

  function renderAnchored(line: number) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    return render(
      <QueryClientProvider client={client}>
        <CommentsThread
          projectId="p1"
          targetType="code_file"
          targetId="v1"
          anchor={{ file: "model.py", line }}
        />
      </QueryClientProvider>,
    );
  }

  it("shows only the thread anchored to the given line, with its reply", async () => {
    get.mockResolvedValue({ data: [LINE_12_ROOT, LINE_12_REPLY, LINE_40_ROOT] });
    renderAnchored(12);

    expect(await screen.findByText("Off-by-one here?")).toBeTruthy();
    expect(screen.getByText("Fixed in the next version.")).toBeTruthy();
    expect(screen.queryByText("Unrelated, different line.")).toBeNull();
    expect(screen.getByText(/Line 12 \(2\)/)).toBeTruthy();
  });

  it("posts a new root comment carrying the anchor", async () => {
    get.mockResolvedValue({ data: [] });
    post.mockResolvedValue({ data: {} });
    renderAnchored(7);

    const input = await screen.findByPlaceholderText("Add a comment…");
    fireEvent.change(input, { target: { value: "Watch this line." } });
    fireEvent.submit(input.closest("form")!);

    await vi.waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        "/api/v1/projects/{project_id}/comments",
        expect.objectContaining({
          body: expect.objectContaining({
            body_md: "Watch this line.",
            parent_id: null,
            anchor: { file: "model.py", line: 7 },
          }),
        }),
      ),
    );
  });

  it("never shows the Summarize button for an anchored thread", async () => {
    get.mockResolvedValue({ data: [LINE_12_ROOT] });
    renderAnchored(12);

    await screen.findByText("Off-by-one here?");
    expect(screen.queryByText(/Summarize/)).toBeNull();
  });
});
