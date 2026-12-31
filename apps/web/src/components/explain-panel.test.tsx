// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const post = vi.hoisted(() =>
  vi.fn(async () => ({
    data: { predicted_class: "d c b a", output_text: "d c b a", confidence: 0.9, probabilities: [] },
  })),
);

vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => {
      if (path === "/api/v1/runs/{run_id}") {
        return { data: { ml_model_id: "m1", dataset_version_id: "v1" } };
      }
      if (path === "/api/v1/models/{model_id}") return { data: { task: "seq2seq" } };
      if (path === "/api/v1/dataset-versions/{version_id}") return { data: { dataset_id: "d1" } };
      if (path === "/api/v1/datasets/{dataset_id}") return { data: { modality: "tabular" } };
      return { data: [] };
    },
    POST: post,
  },
  errorMessage: (e: unknown) => String(e),
}));

import { ExplainPanel } from "./explain-panel";

afterEach(cleanup);

describe("explain panel, text-to-text model", () => {
  it("takes a sentence and shows the answer, though the data is a table", async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ExplainPanel versionId="rv1" runId="r1" />
      </QueryClientProvider>,
    );
    const input = await screen.findByPlaceholderText("Type a sentence");
    fireEvent.change(input, { target: { value: "a b c d" } });
    fireEvent.click(screen.getByRole("button", { name: "Inspect" }));

    expect(await screen.findByText("d c b a")).toBeTruthy();
    expect(post).toHaveBeenCalledWith("/api/v1/registry-versions/{version_id}/predict-sample", {
      params: { path: { version_id: "rv1" } },
      body: { text: "a b c d" },
    });
    expect(screen.queryByRole("button", { name: "Compute" })).toBeNull();
  });
});
