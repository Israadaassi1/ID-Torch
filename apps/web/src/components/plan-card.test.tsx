// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
const post = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { GET: (...a: unknown[]) => get(...a), POST: (...a: unknown[]) => post(...a) },
  errorMessage: (e: unknown) => String(e),
}));

import { PlanCard } from "@/components/agent-panel";

function step(id: string, title: string, mutating: boolean) {
  return {
    id,
    ordinal: 1,
    title,
    tool_name: "tool",
    tool_args: {},
    mutating,
    status: "pending",
    result_summary: null,
  };
}

// Two mutating steps + one read-only step (no checkbox).
const PLAN = {
  id: "plan1",
  status: "awaiting_approval",
  title: "Proposed actions",
  steps: [
    step("s1", "Create dataset", true),
    step("s2", "Start training", true),
    step("s3", "Read metrics", false),
  ],
};

function renderCard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <PlanCard planId="plan1" onResolved={() => {}} />
    </QueryClientProvider>,
  );
}

/** The body of the last POST to an endpoint whose path matches `re`. */
function lastPostBody(re: RegExp): Record<string, unknown> {
  const call = [...post.mock.calls].reverse().find((c) => re.test(String(c[0])));
  return (call![1] as { body: Record<string, unknown> }).body;
}

beforeEach(() => {
  get.mockReset();
  post.mockReset();
  post.mockResolvedValue({ error: undefined });
});
afterEach(cleanup);

describe("PlanCard approval gate", () => {
  it("approves all mutating steps (step_ids=null) by default", async () => {
    get.mockResolvedValue({ data: PLAN });
    renderCard();
    fireEvent.click(await screen.findByRole("button", { name: /approve/i }));

    await waitFor(() => expect(post).toHaveBeenCalledWith(expect.stringMatching(/approve/), expect.anything()));
    // null = "run every proposed mutating step".
    expect(lastPostBody(/approve/).step_ids).toBeNull();
  });

  it("approves only the still-checked mutating steps after one is unchecked", async () => {
    get.mockResolvedValue({ data: PLAN });
    const { container } = renderCard();
    await screen.findByText("Create dataset");

    // Only mutating steps render a checkbox (2), both checked by default.
    const boxes = container.querySelectorAll<HTMLInputElement>('input[type="checkbox"]');
    expect(boxes).toHaveLength(2);
    fireEvent.click(boxes[0]); // uncheck s1

    fireEvent.click(screen.getByRole("button", { name: /approve/i }));
    await waitFor(() => expect(post).toHaveBeenCalledWith(expect.stringMatching(/approve/), expect.anything()));
    // s1 dropped, s2 kept — never the read-only s3 (it has no checkbox).
    expect(lastPostBody(/approve/).step_ids).toEqual(["s2"]);
  });

  it("posts to the reject endpoint when rejected", async () => {
    get.mockResolvedValue({ data: PLAN });
    renderCard();
    fireEvent.click(await screen.findByRole("button", { name: /reject/i }));
    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(expect.stringMatching(/reject/), expect.anything()),
    );
  });
});
