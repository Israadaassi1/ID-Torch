// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react";
import { createRef } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useSvgPngExport } from "./use-chart-export";

/** The rasterizer needs a real browser (image decoding, canvas), so the happy
 *  path stays browser-tier as it always was for LineChart — see
 *  chart-export.ts's own note. In jsdom an `Image` never fires load *or*
 *  error, so it simply hangs; stubbing that one seam is what makes the
 *  hook's actual contract testable, and that contract is the reason the hook
 *  exists rather than a second copy of the logic: a failed export has to
 *  surface as a message and leave the chart on screen. */

function stubImageFailure(): void {
  class FailingImage {
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    set src(_value: string) {
      // Asynchronous, like a real decode, so the hook is exercised through
      // a genuine await rather than a synchronous throw.
      setTimeout(() => this.onerror?.(), 0);
    }
  }
  vi.stubGlobal("Image", FailingImage);
}

type HookState = { exportError: string | null; exportPng: () => Promise<void> };

function Harness({ onState }: { onState: (state: HookState) => void }) {
  const { svgRef, exportError, exportPng } = useSvgPngExport("Feature projection", 560, 280);
  onState({ exportError, exportPng });
  return <svg ref={svgRef} data-testid="chart" />;
}

function mount() {
  const states: HookState[] = [];
  const utils = render(<Harness onState={(s) => states.push(s)} />);
  return { ...utils, latest: () => states[states.length - 1] };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("useSvgPngExport", () => {
  it("surfaces a rasterization failure as a message instead of throwing", async () => {
    stubImageFailure();
    const { latest } = mount();
    await act(async () => {
      await latest().exportPng();
    });
    expect(latest().exportError).toBe("Could not rasterize the chart.");
  });

  it("leaves the chart rendered after a failed export", async () => {
    stubImageFailure();
    const { latest, getByTestId } = mount();
    await act(async () => {
      await latest().exportPng();
    });
    expect(getByTestId("chart")).toBeTruthy();
  });

  it("clears a previous error when the export is retried", async () => {
    stubImageFailure();
    const { latest } = mount();
    await act(async () => {
      await latest().exportPng();
    });
    expect(latest().exportError).toBeTruthy();

    // A stale error left under a chart that then exported fine would be
    // worse than no message at all.
    const serialize = vi
      .spyOn(XMLSerializer.prototype, "serializeToString")
      .mockImplementation(() => {
        throw new Error("boom");
      });
    await act(async () => {
      await latest().exportPng();
    });
    expect(latest().exportError).toBe("boom");
    serialize.mockRestore();
  });

  it("does nothing when the svg ref was never attached", async () => {
    // A guard, not a formality: exportPng is reachable from a click before
    // the chart has mounted its svg.
    function Detached({ onReady }: { onReady: (fn: () => Promise<void>) => void }) {
      const { exportPng } = useSvgPngExport("x", 10, 10);
      onReady(exportPng);
      return null;
    }
    const ref = createRef<() => Promise<void>>();
    render(
      <Detached
        onReady={(fn) => {
          (ref as { current: (() => Promise<void>) | null }).current = fn;
        }}
      />,
    );
    const serialize = vi.spyOn(XMLSerializer.prototype, "serializeToString");
    await act(async () => {
      await ref.current?.();
    });
    expect(serialize).not.toHaveBeenCalled();
    serialize.mockRestore();
  });
});
