// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { GET: (...a: unknown[]) => get(...a) },
}));

import { CompareResults } from "@/components/compare-results";

afterEach(() => {
  cleanup();
  get.mockReset();
});

const METRICS: Record<string, unknown> = {
  a: [
    { split: "train", name: "loss", points: [[1, 0.9], [2, 0.5]] },
    { split: "val", name: "accuracy", points: [[1, 0.6], [2, 0.8]] },
  ],
  b: [{ split: "val", name: "accuracy", points: [[1, 0.7], [2, 0.9]] }],
};

function renderResults() {
  get.mockImplementation(async (_path: string, init: { params: { path: { run_id: string } } }) => ({
    data: METRICS[init.params.path.run_id] ?? [],
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <CompareResults
        runIds={["a", "b"]}
        runNames={{ a: "baseline", b: "bigger-lr" }}
        configDiff={[{ key: "lr", values: { a: 0.001, b: 0.01 } }]}
        metricDeltas={[
          { key: "val/accuracy", finals: { a: 0.8, b: 0.9 } },
          { key: "val/loss", finals: { a: 0.5, b: 0.6 } },
        ]}
      />
    </QueryClientProvider>,
  );
}

describe("CompareResults", () => {
  it("labels every table column with its run name", async () => {
    renderResults();
    await screen.findByRole("img", { name: "val/accuracy by run" });
    const tables = screen.getAllByRole("table");
    for (const table of tables.filter((t) => !t.closest("details"))) {
      expect(within(table).getByRole("columnheader", { name: "baseline" })).toBeTruthy();
      expect(within(table).getByRole("columnheader", { name: "bigger-lr" })).toBeTruthy();
    }
  });

  it("shows only the config keys that differ, per run", async () => {
    renderResults();
    const row = (await screen.findByRole("rowheader", { name: "lr" })).closest("tr")!;
    expect(within(row).getByText("0.001")).toBeTruthy();
    expect(within(row).getByText("0.01")).toBeTruthy();
  });

  it("marks the best run per metric, judging accuracy up and loss down", async () => {
    renderResults();
    const acc = (await screen.findByRole("rowheader", { name: "val/accuracy" })).closest("tr")!;
    const loss = screen.getByRole("rowheader", { name: "val/loss" }).closest("tr")!;
    // accuracy: bigger-lr (0.9) is best; loss: baseline (0.5) is best.
    expect(within(acc).getByText("0.9000").parentElement?.textContent).toContain("(best)");
    expect(within(acc).getByText("0.8000").parentElement?.textContent).not.toContain("(best)");
    expect(within(loss).getByText("0.5000").parentElement?.textContent).toContain("(best)");
  });

  it("shows deltas from the first run, coloured by whether the change helped", async () => {
    renderResults();
    const acc = (await screen.findByRole("rowheader", { name: "val/accuracy" })).closest("tr")!;
    const loss = screen.getByRole("rowheader", { name: "val/loss" }).closest("tr")!;
    expect(within(acc).getByText("+0.1000").className).toContain("text-success"); // accuracy up: better
    expect(within(loss).getByText("+0.1000").className).toContain("text-danger"); // loss up: worse
  });

  it("overlays the compared runs on one chart per metric, in run order", async () => {
    renderResults();
    const chart = await screen.findByRole("img", { name: "val/accuracy by run" });
    const summary = document.getElementById(chart.getAttribute("aria-describedby")!)!.textContent!;
    expect(summary).toContain("baseline:");
    expect(summary).toContain("bigger-lr:");
    expect(summary.indexOf("baseline:")).toBeLessThan(summary.indexOf("bigger-lr:"));
    // Only metrics some run has get a chart.
    expect(screen.getByRole("img", { name: "train/loss by run" })).toBeTruthy();
    expect(screen.queryByRole("img", { name: "val/mse by run" })).toBeNull();
  });

  it("says configs are identical when nothing differs", async () => {
    get.mockResolvedValue({ data: [] });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <CompareResults runIds={["a", "b"]} runNames={{}} configDiff={[]} metricDeltas={[]} />
      </QueryClientProvider>,
    );
    expect(await screen.findByText("Configs are identical.")).toBeTruthy();
  });
});
