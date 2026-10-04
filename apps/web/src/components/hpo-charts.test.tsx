// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { HpoCharts, InfluenceBars, ParallelCoordinates } from "@/components/hpo-charts";
import type { Trial } from "@/lib/hpo";

afterEach(cleanup);

const trial = (number: number, params: Record<string, unknown>, value: number | null): Trial => ({
  number,
  params,
  value,
  state: value === null ? "PRUNED" : "COMPLETE",
});

const many: Trial[] = Array.from({ length: 10 }, (_, i) =>
  trial(i, { lr: 10 ** -(1 + i * 0.4), opt: i % 2 ? "sgd" : "adam" }, 0.5 + i * 0.04),
);

describe("ParallelCoordinates", () => {
  it("draws one line per scored trial and highlights only the best", () => {
    const { container } = render(<ParallelCoordinates trials={many} direction="maximize" />);
    const lines = container.querySelectorAll("polyline");
    expect(lines).toHaveLength(10);
    const gold = [...lines].filter((l) => l.getAttribute("stroke") === "#FBBF24");
    expect(gold).toHaveLength(1);
    expect(gold[0].querySelector("title")?.textContent).toContain("Trial 9");
  });

  it("highlights the lowest value when minimizing", () => {
    const { container } = render(<ParallelCoordinates trials={many} direction="minimize" />);
    const gold = [...container.querySelectorAll("polyline")].find((l) => l.getAttribute("stroke") === "#FBBF24");
    expect(gold?.querySelector("title")?.textContent).toContain("Trial 0");
  });

  it("draws the best trial on top of the others", () => {
    const { container } = render(<ParallelCoordinates trials={many} direction="maximize" />);
    const lines = [...container.querySelectorAll("polyline")];
    expect(lines[lines.length - 1].getAttribute("stroke")).toBe("#FBBF24");
  });

  it("labels axes, marks log scales, and names the objective axis", () => {
    render(<ParallelCoordinates trials={many} direction="maximize" />);
    expect(screen.getByText("lr (log)")).toBeTruthy();
    expect(screen.getByText("opt")).toBeTruthy();
    expect(screen.getByText("objective ↑")).toBeTruthy();
  });

  it("describes itself for screen readers, including the best trial", () => {
    render(<ParallelCoordinates trials={many} direction="maximize" />);
    const chart = screen.getByRole("img");
    const label = chart.getAttribute("aria-label")!;
    expect(label).toContain("10 trials across 2 parameters");
    expect(label).toContain("Trial 9");
    expect(label).toContain("table below");
  });

  it("breaks a line at a missing parameter instead of drawing across the gap", () => {
    const { container } = render(
      <ParallelCoordinates
        direction="maximize"
        trials={[
          trial(0, { a: 1, b: 1, c: 1 }, 0.5),
          trial(1, { a: 2, c: 2 }, 0.9), // no "b"
          trial(2, { a: 3, b: 3, c: 3 }, 0.1),
        ]}
      />,
    );
    const partial = [...container.querySelectorAll("polyline")].filter((l) =>
      l.querySelector("title")?.textContent?.includes("Trial 1"),
    );
    // a and c are not adjacent axes here (b sits between), so the gap splits it into pieces.
    expect(partial.length).toBeGreaterThanOrEqual(1);
    for (const p of partial) expect(p.getAttribute("points")!.split(" ").length).toBeGreaterThanOrEqual(2);
  });
});

describe("InfluenceBars", () => {
  it("ranks parameters and labels the result as an estimate", () => {
    render(<InfluenceBars trials={many} />);
    expect(screen.getByText("Estimated parameter influence")).toBeTruthy();
    expect(screen.getByRole("meter", { name: "Influence of lr" })).toBeTruthy();
    expect(screen.getByText(/rough estimate from 10 trials/i)).toBeTruthy();
  });

  it("explains itself instead of guessing when there are too few trials", () => {
    render(<InfluenceBars trials={many.slice(0, 3)} />);
    expect(screen.getByText(/needs at least 6 completed trials \(3 so far\)/)).toBeTruthy();
    expect(screen.queryByRole("meter")).toBeNull();
  });
});

describe("HpoCharts", () => {
  it("renders nothing with fewer than two scored trials", () => {
    const { container } = render(<HpoCharts trials={[trial(0, { a: 1 }, 0.5), trial(1, { a: 2 }, null)]} direction="maximize" />);
    expect(container.firstChild).toBeNull();
  });

  it("notes trials that could not be drawn", () => {
    render(<HpoCharts trials={[...many, trial(50, { lr: 0.5, opt: "adam" }, null)]} direction="maximize" />);
    expect(screen.getByText(/1 trial without a value not drawn/)).toBeTruthy();
  });
});
