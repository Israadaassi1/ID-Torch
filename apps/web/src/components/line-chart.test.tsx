// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { LineChart, type Series } from "@/components/line-chart";

afterEach(cleanup);

function coords(container: HTMLElement): number[][] {
  const points = container.querySelector("polyline")!.getAttribute("points")!;
  return points.split(" ").map((pair) => pair.split(",").map(Number));
}

describe("LineChart", () => {
  it("shows a placeholder when there is no data", () => {
    const { getByText } = render(<LineChart series={[]} />);
    expect(getByText(/waiting for data/i)).toBeTruthy();
  });

  it("maps data into the viewbox with the y-axis inverted (max at top)", () => {
    // height=180, width=560, pad=8 (defaults). Points span x 0..10, y 0..10.
    const { container } = render(
      <LineChart series={[{ label: "loss", points: [[0, 10], [10, 0]] }]} />,
    );
    const [p0, p1] = coords(container);
    // x: min -> left pad (8), max -> width-pad (552).
    expect(p0[0]).toBeCloseTo(8);
    expect(p1[0]).toBeCloseTo(552);
    // y inverted: the yMax point (10) sits at the TOP (pad=8), yMin (0) at the
    // bottom (height-pad=172). Getting this backwards renders the chart flipped.
    expect(p0[1]).toBeCloseTo(8);
    expect(p1[1]).toBeCloseTo(172);
  });

  it("produces only finite coords for a flat line (no divide-by-zero)", () => {
    const { container } = render(
      <LineChart series={[{ label: "flat", points: [[0, 5], [1, 5], [2, 5]] }]} />,
    );
    const nums = container
      .querySelector("polyline")!
      .getAttribute("points")!
      .split(/[ ,]/)
      .map(Number);
    expect(nums.every(Number.isFinite)).toBe(true);
  });

  it("cycles the color palette when there are more series than colors", () => {
    const series: Series[] = Array.from({ length: 6 }, (_, i) => ({
      label: `s${i}`,
      points: [[0, i]],
    }));
    const { container } = render(<LineChart series={series} />);
    const polys = [...container.querySelectorAll("polyline")];
    expect(polys).toHaveLength(6);
    // 6th series (index 5) wraps (5 % 5 === 0) to the first series' color.
    expect(polys[5].getAttribute("stroke")).toBe(polys[0].getAttribute("stroke"));
  });

  it("names the chart and describes it with a text summary", () => {
    render(
      <LineChart
        title="Loss"
        valueFormat={(v) => v.toFixed(2)}
        series={[{ label: "train/loss", points: [[1, 0.9], [2, 0.3]] }]}
      />,
    );
    const chart = screen.getByRole("img", { name: "Loss" });
    const described = chart.getAttribute("aria-describedby")!;
    expect(document.getElementById(described)!.textContent).toBe(
      "train/loss: 2 points, from 0.90 to 0.30; lowest 0.30 at step 2, highest 0.90 at step 1.",
    );
  });

  it("offers the same numbers as a table, with gaps shown as a dash", () => {
    render(
      <LineChart
        title="Validation"
        valueFormat={(v) => v.toFixed(1)}
        series={[
          { label: "train", points: [[1, 0.9], [3, 0.5]] },
          { label: "val", points: [[2, 0.8]] },
        ]}
      />,
    );
    const table = screen.getByRole("table", { name: "Validation" });
    const rows = within(table)
      .getAllByRole("row")
      .map((r) => [...r.querySelectorAll("th, td")].map((c) => c.textContent));
    expect(rows).toEqual([
      ["step", "train", "val"],
      ["1", "0.9", "—"],
      ["2", "—", "0.8"],
      ["3", "0.5", "—"],
    ]);
  });

  it("renders no table when there is no data", () => {
    render(<LineChart series={[]} />);
    expect(screen.queryByRole("table")).toBeNull();
  });
});
