// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
const post = vi.fn();
const patch = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: (...a: unknown[]) => get(...a),
    POST: (...a: unknown[]) => post(...a),
    PATCH: (...a: unknown[]) => patch(...a),
  },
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
  patch.mockReset();
  post.mockResolvedValue({ error: undefined });
  patch.mockResolvedValue({ error: undefined });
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

describe("PlanCard step argument editing", () => {
  const withArgs = {
    ...PLAN,
    steps: [
      { ...step("s1", "Start training", true), tool_args: { epochs: 5 } },
      { ...step("s3", "Read metrics", false), tool_args: { run_id: "r1" } },
    ],
  };

  it("offers editing only for mutating steps while awaiting approval", async () => {
    get.mockResolvedValue({ data: withArgs });
    renderCard();
    await screen.findByText("Start training");
    expect(screen.getAllByRole("button", { name: /edit args/i })).toHaveLength(1);
    // Read-only step still shows what it will run with.
    expect(screen.getByText('{"run_id":"r1"}')).toBeTruthy();
  });

  it("PATCHes the edited arguments for that step", async () => {
    get.mockResolvedValue({ data: withArgs });
    renderCard();
    fireEvent.click(await screen.findByRole("button", { name: /edit args/i }));
    fireEvent.change(screen.getByLabelText(/step arguments/i), {
      target: { value: '{"epochs": 10}' },
    });
    fireEvent.click(screen.getByRole("button", { name: /^save$/i }));

    await waitFor(() => expect(patch).toHaveBeenCalledTimes(1));
    const [path, init] = patch.mock.calls[0] as [string, { params: { path: unknown }; body: unknown }];
    expect(path).toMatch(/steps\/\{step_id\}/);
    expect(init.params.path).toEqual({ plan_id: "plan1", step_id: "s1" });
    expect(init.body).toEqual({ tool_args: { epochs: 10 } });
  });

  it("blocks invalid JSON without calling the API", async () => {
    get.mockResolvedValue({ data: withArgs });
    renderCard();
    fireEvent.click(await screen.findByRole("button", { name: /edit args/i }));
    fireEvent.change(screen.getByLabelText(/step arguments/i), { target: { value: "[1, 2]" } });
    fireEvent.click(screen.getByRole("button", { name: /^save$/i }));

    expect(await screen.findByText(/must be a JSON object/i)).toBeTruthy();
    expect(patch).not.toHaveBeenCalled();
  });

  it("offers Dismiss instead of Approve once a plan is no longer awaiting", async () => {
    get.mockResolvedValue({ data: { ...withArgs, status: "completed" } });
    renderCard();
    expect(await screen.findByRole("button", { name: /dismiss/i })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /approve/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /edit args/i })).toBeNull();
  });
});
