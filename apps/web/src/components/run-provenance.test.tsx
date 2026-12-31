// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { RunProvenance } from "./run-provenance";

vi.mock("@/lib/api/client", () => ({ api: { GET: async () => ({ data: {} }) } }));
afterEach(cleanup);

const show = (environment: Record<string, unknown>) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <RunProvenance seed={1} datasetVersionId={null} environment={environment} />
    </QueryClientProvider>,
  );

describe("RunProvenance", () => {
  it("lists the recorded packages, collapsed", () => {
    show({ python_version: "3.13.5", packages: { numpy: "2.1.0", torch: "2.6.0" } });
    const details = screen.getByText("Installed packages (2)").closest("details")!;
    expect(details.open).toBe(false);
    expect(screen.getByText("torch 2.6.0")).toBeTruthy();
  });

  it("still renders an older run that recorded none", () => {
    show({ python_version: "3.12.1" });
    expect(screen.getByText("Python 3.12.1")).toBeTruthy();
    expect(screen.queryByText(/Installed packages/)).toBeNull();
  });
});
