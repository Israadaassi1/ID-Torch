// @vitest-environment jsdom
import { cleanup, render } from "@testing-library/react";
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
});
