// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { RunProgressCard } from "@/components/run-progress";
import type { BestEpoch, LiveProgress, RunProgress, SysGauges } from "@/lib/training-progress";

afterEach(cleanup);

const running: RunProgress = { done: 3, total: 10, fraction: 0.3, elapsedSeconds: 65, etaSeconds: 140 };
const best: BestEpoch = { series: "val/accuracy", epoch: 2, value: 0.93, latest: 0.9 };

describe("RunProgressCard", () => {
  it("shows the epoch count, elapsed time, ETA and an accessible progress bar", () => {
    render(<RunProgressCard status="running" progress={running} best={null} />);
    expect(screen.getByText(/Epoch 3/)).toBeTruthy();
    expect(screen.getByText(/\/ 10/)).toBeTruthy();
    expect(screen.getByText("elapsed 1m 05s")).toBeTruthy();
    expect(screen.getByText("~2m 20s left")).toBeTruthy();

    const bar = screen.getByRole("progressbar", { name: "Training progress" });
    expect(bar.getAttribute("aria-valuenow")).toBe("3");
    expect(bar.getAttribute("aria-valuemax")).toBe("10");
    expect(bar.getAttribute("aria-valuetext")).toBe("30% — epoch 3 of 10");
  });

  it("names the best checkpoint and notes when the latest epoch is worse", () => {
    render(<RunProgressCard status="running" progress={running} best={best} />);
    expect(screen.getByText(/Best checkpoint:/).textContent).toContain("val/accuracy 0.9300");
    expect(screen.getByText(/Best checkpoint:/).textContent).toContain("at epoch 2");
    expect(screen.getByText(/latest 0\.9000/)).toBeTruthy();
  });

  it("omits the 'latest' hint when the best epoch is the current one", () => {
    render(
      <RunProgressCard status="running" progress={running} best={{ ...best, epoch: 3, latest: 0.93 }} />,
    );
    expect(screen.queryByText(/latest/)).toBeNull();
  });

  it("shows no ETA for a finished run and fills the bar", () => {
    const done: RunProgress = { done: 10, total: 10, fraction: 1, elapsedSeconds: 300, etaSeconds: null };
    const { container } = render(<RunProgressCard status="succeeded" progress={done} best={null} />);
    expect(screen.queryByText(/left/)).toBeNull();
    expect(container.querySelector(".bg-success")).not.toBeNull();
  });

  it("still reports epochs when the plan's total is unknown, without a bar", () => {
    const unknown: RunProgress = { done: 4, total: null, fraction: null, elapsedSeconds: 40, etaSeconds: null };
    render(<RunProgressCard status="running" progress={unknown} best={null} />);
    expect(screen.getByText(/Epoch 4/)).toBeTruthy();
    expect(screen.queryByRole("progressbar")).toBeNull();
  });

  it("renders nothing for a run with no epochs and no plan", () => {
    const empty: RunProgress = { done: 0, total: null, fraction: null, elapsedSeconds: null, etaSeconds: null };
    const { container } = render(<RunProgressCard status="queued" progress={empty} best={null} />);
    expect(container.firstChild).toBeNull();
  });

  it("shows system gauges once they have data (R2.1)", () => {
    const sys: SysGauges = { lr: 0.0008, gradNorm: 1.2345, throughput: 256.7, gpuMemoryMb: null };
    render(<RunProgressCard status="running" progress={running} best={null} sys={sys} />);
    expect(screen.getByText("LR")).toBeTruthy();
    expect(screen.getByText("8.00e-4")).toBeTruthy();
    expect(screen.getByText("Grad norm")).toBeTruthy();
    expect(screen.getByText("1.2345")).toBeTruthy();
    expect(screen.getByText("Throughput")).toBeTruthy();
    expect(screen.getByText("256.7/s")).toBeTruthy();
    expect(screen.queryByText("GPU mem")).toBeNull();
  });

  it("shows GPU memory only when present (CPU-only runs never emit it)", () => {
    const sys: SysGauges = { lr: null, gradNorm: null, throughput: null, gpuMemoryMb: 512 };
    render(<RunProgressCard status="running" progress={running} best={null} sys={sys} />);
    expect(screen.getByText("GPU mem")).toBeTruthy();
    expect(screen.getByText("512 MB")).toBeTruthy();
  });

  const live: LiveProgress = {
    epoch: 4,
    step: 12,
    steps: 100,
    loss: 0.5,
    samples_per_second: 340,
    eta_seconds: 8,
  };

  it("shows where the trainer is inside the epoch", () => {
    render(<RunProgressCard status="running" progress={running} best={null} live={live} />);
    expect(screen.getByText("epoch 4: step 12 / 100")).toBeTruthy();
    expect(screen.getByText("loss 0.5000")).toBeTruthy();
    expect(screen.getByText("340.0 samples/s")).toBeTruthy();
    expect(screen.getByText("~8s left in epoch")).toBeTruthy();
    expect(screen.queryByText(/GPU/)).toBeNull();
  });

  it("drops a step reading that the run has moved past", () => {
    const { rerender } = render(
      <RunProgressCard status="paused" progress={running} best={null} live={live} />,
    );
    expect(screen.queryByText(/step 12/)).toBeNull();
    rerender(
      <RunProgressCard status="running" progress={running} best={null} live={{ ...live, epoch: 3 }} />,
    );
    expect(screen.queryByText(/step 12/)).toBeNull();
  });

  it("shows the first epoch's steps before any epoch or plan is known", () => {
    const empty: RunProgress = { done: 0, total: null, fraction: null, elapsedSeconds: null, etaSeconds: null };
    render(
      <RunProgressCard status="running" progress={empty} best={null} live={{ ...live, epoch: 1, loss: null }} />,
    );
    expect(screen.getByText("epoch 1: step 12 / 100")).toBeTruthy();
    expect(screen.queryByText(/loss/)).toBeNull();
  });

  it("renders no gauge row when no system telemetry has arrived yet", () => {
    const sys: SysGauges = { lr: null, gradNorm: null, throughput: null, gpuMemoryMb: null };
    render(<RunProgressCard status="running" progress={running} best={null} sys={sys} />);
    expect(screen.queryByText("LR")).toBeNull();
  });
});
