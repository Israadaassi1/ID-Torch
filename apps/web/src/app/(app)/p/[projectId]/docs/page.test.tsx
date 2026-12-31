// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const post = vi.hoisted(() => vi.fn());
const summaries = vi.hoisted(() => ({ outOfDate: true as boolean | null }));
const doc = vi.hoisted(() => ({
  id: "d1",
  kind: "model_card",
  target_id: "m1",
  title: "Model Card",
  version: 1,
  content_md: "# Model Card",
  pinned_sections: [],
}));

vi.mock("next/navigation", () => ({ useParams: () => ({ projectId: "p1" }) }));
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => {
      if (path.endsWith("/{project_id}/documents")) {
        return { data: [{ ...doc, out_of_date: summaries.outOfDate }] };
      }
      return { data: path.endsWith("/history") ? [doc] : doc };
    },
    POST: (...a: unknown[]) => post(...a),
  },
  errorMessage: (e: unknown) => String(e),
}));

import DocsPage from "./page";

afterEach(() => {
  cleanup();
  post.mockReset();
});

async function open() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <DocsPage />
    </QueryClientProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: /^Model Card/ }));
  await screen.findByRole("heading", { name: "Model Card", level: 1 });
}

describe("DocsPage out-of-date documents", () => {
  it("marks one and regenerates that very document", async () => {
    post.mockResolvedValue({ data: doc });
    summaries.outOfDate = true;
    await open();
    expect(screen.getByText("Out of date")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Regenerate" }));
    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        "/api/v1/projects/{project_id}/documents/generate",
        expect.objectContaining({ body: { kind: "model_card", target_id: "m1" } }),
      ),
    );
  });

  it("says nothing about a current document", async () => {
    summaries.outOfDate = false;
    await open();
    expect(screen.queryByText("Out of date")).toBeNull();
    expect(screen.queryByText(/not tracked/i)).toBeNull();
    expect(screen.queryByRole("button", { name: "Regenerate" })).toBeNull();
  });

  it("does not let an untracked document look current", async () => {
    summaries.outOfDate = null;
    await open();
    expect(screen.getByText("Not tracked")).toBeTruthy();
    expect(screen.getByText(/whether this is still current is not tracked/i)).toBeTruthy();
    expect(screen.queryByText("Out of date")).toBeNull();
  });
});
