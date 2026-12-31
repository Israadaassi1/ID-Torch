// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ChartManifest, ChartPayload } from "@/components/dataset-charts";
import { DatasetReport, reportCharts } from "@/components/dataset-report";
import { useAuth } from "@/lib/auth-store";
import { printHtml } from "@/lib/doc-export";

vi.mock("@/lib/doc-export", async (original) => ({
  ...(await original<typeof import("@/lib/doc-export")>()),
  printHtml: vi.fn(),
}));

const payloads: Record<string, ChartPayload> = {
  class_distribution: {
    key: "class_distribution",
    type: "bar",
    title: "Class distribution",
    labels: ["cats", "dogs"],
    values: [20, 2],
  },
  hist_age: {
    key: "hist_age",
    type: "histogram",
    title: "Distribution of age",
    bin_edges: [0, 5, 10],
    counts: [3, 7],
  },
};

const manifest: ChartManifest = { charts: Object.values(payloads) };

beforeEach(() => {
  vi.spyOn(useAuth.getState(), "ensureFreshToken").mockResolvedValue(null);
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.mocked(printHtml).mockClear();
});

function serve(respond: (key: string) => Response | Promise<Response>) {
  vi.stubGlobal("fetch", async (url: string) => respond(decodeURIComponent(url.split("/").pop()!)));
}

const ok = (key: string) => new Response(JSON.stringify(payloads[key]));

function mount(props: { manifest?: ChartManifest | null; markdown?: string } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retryDelay: 1 } } });
  return render(
    <QueryClientProvider client={client}>
      <DatasetReport
        versionId="v1"
        title="pets: dataset report"
        markdown={props.markdown ?? "## Overview\n\nTwo classes."}
        manifest={props.manifest === undefined ? manifest : props.manifest}
        findings={[]}
      />
    </QueryClientProvider>,
  );
}

const printButton = () => screen.getByRole("button", { name: "Print / PDF" }) as HTMLButtonElement;

describe("DatasetReport", () => {
  it("prints the report with its charts and their text", async () => {
    serve(ok);
    mount();
    await screen.findByText("Distribution of age");
    fireEvent.click(printButton());

    const printed = new DOMParser().parseFromString(
      vi.mocked(printHtml).mock.calls[0][0],
      "text/html",
    );
    expect(printed.body.textContent).toContain("Two classes.");
    expect(printed.body.textContent).toContain("Class distribution");
    expect(printed.body.textContent).toContain("cats");
    const histogram = printed.querySelector('[role="img"]')!;
    expect(histogram.getAttribute("aria-label")).toBe(
      "10 values from 0 to 10; the fullest bin, 5 to 10, holds 7.",
    );
    // No app stylesheet on paper: the bars carry their own size.
    expect((histogram.firstElementChild as HTMLElement).style.height).toMatch(/%$/);
    expect((histogram as HTMLElement).style.height).toBe("96px");
  });

  it.each([
    ["a 404", () => new Response("", { status: 404 })],
    ["a failed request", () => Promise.reject(new TypeError("offline"))],
    ["a broken payload", () => new Response("{")],
  ])("still renders when a chart is %s", async (_name, broken) => {
    serve((key) => (key === "hist_age" ? broken() : ok(key)));
    mount();
    expect(await screen.findByText(/“Distribution of age” could not be loaded/)).toBeTruthy();
    expect(screen.getByText("Two classes.")).toBeTruthy();
    expect(screen.getByText("cats")).toBeTruthy();
  });

  it.each([
    ["a server error", () => new Response("", { status: 503 })],
    ["a network error", () => Promise.reject(new TypeError("offline"))],
  ])("retries a chart after %s", async (_name, fail) => {
    let attempts = 0;
    serve((key) => (key === "hist_age" && attempts++ === 0 ? fail() : ok(key)));
    mount();
    expect(await screen.findByText("Distribution of age")).toBeTruthy();
    expect(screen.queryByText(/could not be loaded/)).toBeNull();
  });

  it("does not retry a chart the server says is not there", async () => {
    let attempts = 0;
    serve((key) => {
      if (key !== "hist_age") return ok(key);
      attempts++;
      return new Response("", { status: 404 });
    });
    mount();
    await screen.findByText(/could not be loaded/);
    expect(attempts).toBe(1);
  });

  it("renders and can be printed with no charts at all", async () => {
    mount({ manifest: null });
    expect(screen.getByText("Two classes.")).toBeTruthy();
    await waitFor(() => expect(printButton().disabled).toBe(false));
  });

  it("shows no image the model wrote", () => {
    mount({ manifest: null, markdown: "![made up](https://example.com/chart.png)" });
    expect(document.querySelector("img")).toBeNull();
  });
});

describe("reportCharts", () => {
  it("caps histograms, keeping the columns that findings name", () => {
    const wide: ChartManifest = {
      charts: [
        ...["a", "b", "c", "d", "e", "f"].map((c) => ({
          key: `hist_${c}`,
          type: "histogram",
          title: c,
        })),
        { key: "correlation_matrix", type: "heatmap", title: "corr" },
      ],
    };
    const keys = reportCharts(wide, [{ evidence: { column: "f" } }]).map((c) => c.key);
    expect(keys).toEqual(["hist_a", "hist_b", "hist_c", "hist_f", "correlation_matrix"]);
  });
});
