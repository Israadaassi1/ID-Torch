// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/api/client", () => ({
  api: { GET: async () => ({ data: [] }) },
  errorMessage: (e: unknown) => String(e),
}));

import { DriftPanel } from "@/components/drift-panel";

afterEach(cleanup);

const renderPanel = (samplingRate: number) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <DriftPanel deploymentId="d1" samplingRate={samplingRate} />
    </QueryClientProvider>,
  );

describe("DriftPanel sampling", () => {
  it("says the input checks cannot run when sampling is off", () => {
    renderPanel(0);
    expect(screen.getByText(/Sampling is off/)).toBeTruthy();
  });

  it("says nothing about sampling when requests are logged", () => {
    renderPanel(0.5);
    expect(screen.queryByText(/Sampling is off/)).toBeNull();
  });
});
