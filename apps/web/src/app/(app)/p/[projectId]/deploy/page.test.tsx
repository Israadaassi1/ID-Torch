// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const handlers = vi.hoisted(() => [] as ((envelope: { event: string; data: object }) => void)[]);
const db = vi.hoisted(() => ({
  runs: [] as object[],
  builds: [] as object[],
  deployment: {} as Record<string, unknown>,
  redeployed: "",
  driftFetches: 0,
}));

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
      if (path.endsWith("/registry")) return { data: [{ id: "m1", name: "Model" }] };
      if (path.endsWith("/{project_id}/runs")) return { data: db.runs };
      if (path.endsWith("/builds")) return { data: db.builds };
      if (path.endsWith("/drift-reports")) db.driftFetches += 1;
      if (path.endsWith("/{project_id}/deployments")) {
        return {
          data: [
            { id: "d1", slug: "ep", registry_version_id: "v1", sampling_rate: 1, ...db.deployment },
          ],
        };
      }
      if (path.endsWith("/metrics")) return { data: { total_predictions: 7 } };
      if (path.endsWith("/{model_id}/versions")) {
        return { data: [{ id: "v2", version: 2, stage: "none", metrics: {} }] };
      }
      return { data: path.endsWith("/{version_id}") ? { registry_model_id: "m1" } : [] };
    },
    POST: async () => ({ data: { status: db.redeployed } }),
  },
  errorMessage: (e: unknown) => String(e),
}));

import DeployPage from "./page";

beforeEach(() => {
  db.runs = [];
  db.builds = [];
  db.deployment = { status: "stopped", active_build_id: "b1" };
});
afterEach(cleanup);
const renderPage = () =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <DeployPage />
    </QueryClientProvider>,
  );
const send = (event: string) => act(() => handlers.forEach((h) => h({ event, data: {} })));

describe("deploy page", () => {
  it("picks up a newly succeeded run and a failed build", async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <DeployPage />
      </QueryClientProvider>,
    );
    await screen.findByRole("option", { name: "Register a run…" });
    await screen.findByText("ep");

    db.runs = [{ id: "r1", name: "Fresh run", status: "succeeded" }];
    send("run.status");
    expect(await screen.findByRole("option", { name: "Fresh run" })).toBeTruthy();

    db.builds = [{ id: "b2", status: "failed", error: "boom" }];
    send("deployment.status_changed");
    await waitFor(() => expect(screen.getByText(/Last redeploy failed/)).toBeTruthy());
  });
});

describe("an endpoint being redeployed", () => {
  it("keeps metrics and Try it while the old build serves", async () => {
    db.deployment = { status: "deploying", active_build_id: "b1" };
    renderPage();
    expect(await screen.findByRole("button", { name: "Try it" })).toBeTruthy();
    expect(await screen.findByText("7 preds")).toBeTruthy();
  });

  it.each([
    ["building", null],
    ["deploying", null],
    ["stopped", "b1"],
  ])("offers neither when %s with build %s", async (status, active_build_id) => {
    db.deployment = { status, active_build_id };
    renderPage();
    await screen.findByText("ep");
    expect(screen.queryByRole("button", { name: "Try it" })).toBeNull();
    expect(screen.queryByText("7 preds")).toBeNull();
  });

  it.each([
    ["healthy", "b1", "Last redeploy failed — still serving the previous version. boom"],
    ["stopped", "b1", "Last redeploy failed — the endpoint is stopped. boom"],
    ["failed", null, "Last build failed — the endpoint is not serving. boom"],
  ])("says what is true after a failed build: %s", async (status, active_build_id, text) => {
    db.deployment = { status, active_build_id };
    db.builds = [{ id: "b2", status: "failed", error: "boom" }];
    renderPage();
    expect((await screen.findByText(/failed —/)).textContent).toBe(text);
  });

  it.each([
    ["deploying", "Redeploying v2. Serving continues until it is healthy."],
    ["building", "Redeploying v2."],
  ])("announces a redeploy that left it %s", async (status, said) => {
    db.redeployed = status;
    renderPage();
    const menu = await screen.findByRole("combobox", { name: "Redeploy another version" });
    fireEvent.change(menu, { target: { value: "v2" } });
    await waitFor(() =>
      expect(screen.getAllByRole("status").map((r) => r.textContent)).toContain(said),
    );
  });
});

describe("a superseded build", () => {
  it.each([
    ["a rollback", "the deployment was rolled back while this build ran."],
    ["a newer build", "a newer build was activated while this one ran."],
  ])("is not shown as a failure after %s", async (_, why) => {
    db.deployment = { status: "healthy", active_build_id: "b1" };
    db.builds = [{ id: "b2", status: "failed", error: `Superseded: ${why}` }];
    renderPage();
    const note = await screen.findByText(/Last redeploy was replaced/);
    expect(note.textContent).toBe(`Last redeploy was replaced: ${why}`);
    expect(note.className).not.toContain("danger");
    expect(screen.queryByText(/failed/)).toBeNull();
  });

  it("leaves a real failure in the error colour", async () => {
    db.deployment = { status: "healthy", active_build_id: "b1" };
    db.builds = [{ id: "b2", status: "failed", error: "Smoke test failed." }];
    renderPage();
    const note = await screen.findByText(/Last redeploy failed/);
    expect(note.textContent).toBe(
      "Last redeploy failed — still serving the previous version. Smoke test failed.",
    );
    expect(note.className).toContain("text-danger");
    expect(screen.queryByText(/was replaced/)).toBeNull();
  });
});

describe("DeployPage drift reports", () => {
  it("reloads them when the server says one changed", async () => {
    db.deployment = { status: "healthy", active_build_id: "b1" };
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Drift" }));
    await waitFor(() => expect(db.driftFetches).toBeGreaterThan(0));
    const before = db.driftFetches;
    act(() => handlers.at(-1)!({ event: "deployment.drift", data: {} }));
    await waitFor(() => expect(db.driftFetches).toBeGreaterThan(before));
  });
});
