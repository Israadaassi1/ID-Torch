// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { datasetVersionMessage, LiveRegion, runStatusMessage } from "@/components/live-region";

afterEach(cleanup);

describe("LiveRegion", () => {
  it("is a polite, atomic status region that is visually hidden", () => {
    render(<LiveRegion message="Run a finished successfully." />);
    const region = screen.getByRole("status");
    expect(region.getAttribute("aria-live")).toBe("polite");
    expect(region.getAttribute("aria-atomic")).toBe("true");
    expect(region.className).toContain("sr-only");
    expect(region.textContent).toBe("Run a finished successfully.");
  });

  it("stays mounted and updates its text when the message changes", () => {
    const { rerender } = render(<LiveRegion message="one" />);
    const region = screen.getByRole("status");
    rerender(<LiveRegion message="two" />);
    expect(screen.getByRole("status")).toBe(region);
    expect(region.textContent).toBe("two");
  });
});

describe("runStatusMessage", () => {
  it("phrases each status", () => {
    expect(runStatusMessage("cnn-1", "succeeded")).toBe("Run cnn-1 finished successfully.");
    expect(runStatusMessage("cnn-1", "failed")).toBe("Run cnn-1 failed.");
    expect(runStatusMessage("cnn-1", "running")).toBe("Run cnn-1 is running.");
    expect(runStatusMessage("cnn-1", "stopped")).toBe("Run cnn-1 was stopped.");
  });
  it("falls back for unknown statuses and stays silent until loaded", () => {
    expect(runStatusMessage("cnn-1", "weird")).toBe("Run cnn-1 is weird.");
    expect(runStatusMessage(undefined, "running")).toBe("");
    expect(runStatusMessage("cnn-1", undefined)).toBe("");
  });
});

describe("datasetVersionMessage", () => {
  it("phrases each status", () => {
    expect(datasetVersionMessage("uploading")).toBe("This version is uploading.");
    expect(datasetVersionMessage("processing")).toBe("This version is being analyzed.");
    expect(datasetVersionMessage("ready")).toBe("This version is ready.");
    expect(datasetVersionMessage("failed")).toBe("This version failed to ingest.");
  });
  it("falls back for an unknown status and stays silent until loaded", () => {
    expect(datasetVersionMessage("weird")).toBe("This version is weird.");
    expect(datasetVersionMessage(undefined)).toBe("");
  });
});
