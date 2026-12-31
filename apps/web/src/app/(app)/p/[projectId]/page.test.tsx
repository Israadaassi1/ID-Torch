// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const handlers = vi.hoisted(() => [] as ((envelope: { event: string; data: object }) => void)[]);
const fetched = vi.hoisted(() => [] as string[]);

vi.mock("next/navigation", () => ({ useParams: () => ({ projectId: "p1" }) }));
vi.mock("@/lib/ws", () => ({
  studioSocket: {
    subscribe: (_channel: string, handler: (typeof handlers)[number]) => {
      handlers.push(handler);
      return () => {};
    },
  },
}));
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: async (path: string) => {
      fetched.push(path.split("/").at(-1)!);
      if (path.endsWith("/{project_id}")) return { data: { name: "Demo", role: "owner" } };
      return { data: path.endsWith("/activity") ? { items: [] } : [] };
    },
  },
}));
vi.mock("@/components/team-card", () => ({ TeamCard: () => null }));
vi.mock("@/components/api-keys-card", () => ({ ApiKeysCard: () => null }));
vi.mock("@/components/project-settings", () => ({ ProjectSettings: () => null }));

import ProjectPage from "./page";

afterEach(cleanup);
const count = (name: string) => fetched.filter((f) => f === name).length;

describe("project overview", () => {
  it("refreshes each summary card when a background job changes it", async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <ProjectPage />
      </QueryClientProvider>,
    );
    const cards = ["runs", "datasets", "deployments", "models", "registry"];
    await waitFor(() => cards.forEach((c) => expect(count(c)).toBe(1)));

    act(() => {
      for (const event of [
        "run.status",
        "dataset.version_status",
        "deployment.status_changed",
        "model.version_created",
        "registry.version_created",
      ]) {
        handlers.forEach((h) => h({ event, data: {} }));
      }
    });
    await waitFor(() => cards.forEach((c) => expect(count(c)).toBe(2)));
  });

  it("fetches nothing for a training run's once-a-second progress", async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <ProjectPage />
      </QueryClientProvider>,
    );
    await waitFor(() => expect(count("activity")).toBeGreaterThan(0));
    await act(async () => new Promise((resolve) => setTimeout(resolve, 20)));
    fetched.length = 0;

    await act(async () => {
      handlers.forEach((h) => h({ event: "run.progress", data: {} }));
      await new Promise((resolve) => setTimeout(resolve, 20));
    });

    expect(fetched).toEqual([]);
  });
});
