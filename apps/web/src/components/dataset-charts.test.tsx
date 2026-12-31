// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ChartBody, type ChartPayload } from "@/components/dataset-charts";
import { downloadDataUrl, svgMarkupToPngDataUrl } from "@/lib/chart-export";

// Rasterizing and saving need a real browser.
vi.mock("@/lib/chart-export", async (original) => ({
  ...(await original<typeof import("@/lib/chart-export")>()),
  svgMarkupToPngDataUrl: vi.fn(async () => "data:image/png;base64,AAAA"),
  downloadDataUrl: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const sample = (name: string) => ({ name, thumbnail_png: `data:image/png;base64,${btoa(name)}` });

const gallery: ChartPayload = {
  key: "image_gallery",
  type: "gallery",
  title: "Sample images",
  classes: [
    { label: "cats", samples: [sample("cats/1.png"), sample("cats/2.png")] },
    { label: "dogs", samples: [sample("dogs/1.png")] },
  ],
};

const shownNames = () => screen.getAllByRole("img").map((img) => img.getAttribute("title"));

async function exportedMarkup(): Promise<string> {
  fireEvent.click(screen.getByRole("button", { name: "Download PNG" }));
  await waitFor(() => expect(downloadDataUrl).toHaveBeenCalled());
  return vi.mocked(svgMarkupToPngDataUrl).mock.calls[0][0];
}

describe("image gallery", () => {
  it("shows one label at a time when filtered", () => {
    render(<ChartBody chart={gallery} />);
    expect(shownNames()).toEqual(["cats/1.png", "cats/2.png", "dogs/1.png"]);
    fireEvent.change(screen.getByLabelText("Label"), { target: { value: "dogs" } });
    expect(shownNames()).toEqual(["dogs/1.png"]);
    fireEvent.change(screen.getByLabelText("Label"), { target: { value: "" } });
    expect(shownNames()).toHaveLength(3);
  });

  it("falls back to every label when the picked one is not in the new chart", () => {
    const { rerender } = render(<ChartBody chart={gallery} />);
    fireEvent.change(screen.getByLabelText("Label"), { target: { value: "dogs" } });
    rerender(
      <ChartBody
        chart={{ ...gallery, classes: [gallery.classes![0], { label: "fish", samples: [] }] }}
      />,
    );
    expect(shownNames()).toEqual(["cats/1.png", "cats/2.png"]);
  });

  it("exports the filtered images as a PNG", async () => {
    render(<ChartBody chart={gallery} />);
    fireEvent.change(screen.getByLabelText("Label"), { target: { value: "dogs" } });
    const markup = await exportedMarkup();
    expect(markup).toContain(sample("dogs/1.png").thumbnail_png);
    expect(markup).not.toContain(sample("cats/1.png").thumbnail_png);
    expect(downloadDataUrl).toHaveBeenCalledWith("sample-images-dogs.png", expect.any(String));
  });

  it("says how many labels are left out", () => {
    render(<ChartBody chart={{ ...gallery, classes_total: 300 }} />);
    expect(screen.getByText("Showing 2 of 300 labels.")).toBeTruthy();
  });

  it("says it is filtered, on the page and in the PNG", async () => {
    render(<ChartBody chart={gallery} />);
    expect(screen.queryByText(/Filtered to label/)).toBeNull();
    fireEvent.change(screen.getByLabelText("Label"), { target: { value: "dogs" } });
    const note = screen.getByText("Filtered to label dogs.");
    // Printing drops anything marked as app chrome.
    expect(note.closest("[data-doc-ui]")).toBeNull();
    expect(await exportedMarkup()).toContain("Filtered to label dogs.");
  });

  it("never splits an emoji when it shortens a label", async () => {
    const label = `${"a".repeat(12)}😀😀😀`;
    render(<ChartBody chart={{ ...gallery, classes: [{ label, samples: [sample("x.png")] }] }} />);
    expect(await exportedMarkup()).toContain(`${"a".repeat(12)}😀…</text>`);
  });

  it("draws the export only when asked", async () => {
    render(<ChartBody chart={gallery} />);
    expect(document.querySelector("image")).toBeNull();
    await exportedMarkup();
    expect(document.querySelector("image")).toBeNull();
  });

  it("offers no filter for a single label", () => {
    render(<ChartBody chart={{ ...gallery, classes: [gallery.classes![0]] }} />);
    expect(screen.queryByLabelText("Label")).toBeNull();
  });
});

describe.each<[string, ChartPayload, string[]]>([
  [
    "bars",
    { key: "c", type: "bar", title: "Class distribution", labels: ["cats", "dogs"], values: [20, 2] },
    ["cats", "dogs", ">20<", "<rect"],
  ],
  [
    "histogram",
    { key: "h", type: "histogram", title: "Speed of km/h", bin_edges: [0, 5, 10], counts: [3, 7] },
    ["10 values from 0 to 10", "<rect"],
  ],
  [
    "heatmap",
    { key: "m", type: "heatmap", title: "Corr", labels: ["a", "b"], matrix: [[1, -0.8], [-0.8, 1]] },
    [">-0.80<", "rgba(248,113,113"],
  ],
  [
    "waveforms",
    {
      key: "w",
      type: "waveform",
      title: "Waveforms",
      clips: [
        {
          name: "dog/bark.wav",
          label: "dog",
          peaks: [[-0.5, 0.5], [-0.2, 0.2]],
          sample_rate: 16000,
          duration_seconds: 1,
          truncated: false,
        },
      ],
    },
    ["dog/bark.wav", "<path"],
  ],
])("PNG export of %s", (_name, chart, expected) => {
  it("downloads the chart drawn as SVG", async () => {
    render(<ChartBody chart={chart} />);
    const markup = await exportedMarkup();
    for (const part of expected) expect(markup).toContain(part);
    // No stylesheet in the file, so nothing may depend on one.
    expect(markup).not.toContain("var(--");
    expect(downloadDataUrl).toHaveBeenCalledWith(
      expect.stringMatching(/\.png$/),
      "data:image/png;base64,AAAA",
    );
  });
});
