// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const post = vi.hoisted(() => vi.fn());
let task = "seq2seq";
let schema: Record<string, unknown> = {};

vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => {
      if (path === "/api/v1/runs/{run_id}") {
        return { data: { ml_model_id: "m1", dataset_version_id: "v1" } };
      }
      if (path === "/api/v1/models/{model_id}") return { data: { task } };
      if (path === "/api/v1/dataset-versions/{version_id}") return { data: { dataset_id: "d1", schema_info: schema } };
      if (path === "/api/v1/datasets/{dataset_id}") return { data: { modality: task === "seq2seq" ? "tabular" : "image" } };
      return { data: [] };
    },
    POST: post,
  },
  errorMessage: (e: unknown) => String(e),
}));

import { ExplainPanel } from "./explain-panel";

afterEach(() => {
  cleanup();
  post.mockReset();
});

const show = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <ExplainPanel versionId="rv1" runId="r1" />
    </QueryClientProvider>,
  );

describe("explain panel, text-to-text model", () => {
  it("takes a sentence and shows the answer, though the data is a table", async () => {
    task = "seq2seq";
    post.mockResolvedValue({
      data: { predicted_class: "d c b a", output_text: "d c b a", confidence: 0.9, probabilities: [] },
    });
    show();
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

describe("explain panel, segmentation and detection models", () => {
  const png = "data:image/png;base64,iVBORw0KGgo=";

  async function inspect(data: object) {
    task = "object_detection";
    post.mockResolvedValue({ data: { confidence: 0.9, probabilities: [], original_png: png, ...data } });
    const { container } = show();
    await screen.findByRole("button", { name: "Choose image…" });
    fireEvent.change(container.querySelector("input[type=file]")!, {
      target: { files: [new File(["x"], "a.png", { type: "image/png" })] },
    });
  }

  it("draws each box where it was found and names it", async () => {
    schema = { kind: "detection_coco" };
    await inspect({
      predicted_class: "dog",
      boxes: [{ label: "dog", color: "#22d3ee", confidence: 0.93, box: [0.25, 0.1, 0.75, 0.5] }],
    });
    const { style } = await screen.findByTestId("found-box");
    expect([style.left, style.top, style.width, style.height]).toEqual(["25%", "10%", "50%", "40%"]);
    expect(screen.getByText("dog").parentElement?.textContent).toContain("93.0% confident");
    // No explanation is asked for: the server refuses one for these models.
    expect(post.mock.calls[0][1].body).toEqual({ image_base64: expect.any(String) });
    expect(screen.queryByRole("combobox")).toBeNull();
  });

  it("says so when nothing was found", async () => {
    schema = { kind: "detection_coco" };
    await inspect({ predicted_class: null, confidence: 0, boxes: [] });
    expect(await screen.findByText(/found nothing/)).toBeTruthy();
  });

  it("shows the painted mask and each class's share", async () => {
    schema = { kind: "segmentation_masks" };
    await inspect({
      predicted_class: "0",
      overlay_png: png,
      regions: [
        { label: "0", color: null, share: 0.8, confidence: 0.99 },
        { label: "1", color: "#22d3ee", share: 0.2, confidence: 0.9 },
      ],
    });
    expect(await screen.findByAltText("Predicted mask")).toBeTruthy();
    expect(screen.getByText("1").parentElement?.textContent).toContain("20.0% of the image");
  });
});
