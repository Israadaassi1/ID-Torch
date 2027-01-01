// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

const post = vi.fn();
let datasets: object[] = [];

vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => ({ data: path.endsWith("/datasets") ? datasets : [] }),
    POST: async (_: string, { body }: { body: object }) => {
      post(body);
      datasets = [{ id: "d1", modality: null, ...body }];
      return { data: datasets[0] };
    },
  },
  errorMessage: (e: unknown) => String(e),
}));
vi.mock("next/navigation", () => ({ useParams: () => ({ projectId: "p1" }) }));
vi.mock("@/lib/ws", () => ({ studioSocket: { subscribe: () => () => {}, setViewing: () => {} } }));

import DataStudioPage from "./page";

afterEach(cleanup);

it("imports a Hugging Face dataset from a viewer link and names it", async () => {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <DataStudioPage />
    </QueryClientProvider>,
  );
  fireEvent.click(screen.getByRole("button", { name: "+" }));
  fireEvent.change(screen.getByPlaceholderText("Dataset name"), { target: { value: "Reviews" } });
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "huggingface" } });
  const link = "https://huggingface.co/datasets/nyu-mll/glue/viewer/sst2/train";
  fireEvent.change(screen.getByLabelText(/^Name or link of a public dataset/), { target: { value: link } });
  fireEvent.click(screen.getByRole("button", { name: "Create" }));

  expect(await screen.findByText("Hugging Face: nyu-mll/glue")).toBeTruthy();
  expect(post).toHaveBeenCalledWith({ name: "Reviews", source: "huggingface", source_ref: link });
});
