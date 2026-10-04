// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
const patch = vi.fn();
const del = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: (...a: unknown[]) => get(...a),
    PATCH: (...a: unknown[]) => patch(...a),
    DELETE: (...a: unknown[]) => del(...a),
  },
  errorMessage: (e: unknown) => String(e),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));

import { ProjectSettings } from "@/components/project-settings";

const PROJECT = {
  id: "p1",
  name: "Vision",
  description: null,
  archived_at: null,
  settings: { auto_approve_agent: false, require_prod_approval: false },
};

function renderCard(project = PROJECT, role: "owner" | "admin" = "owner") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <ProjectSettings project={project} role={role} />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  get.mockReset();
  patch.mockReset();
  del.mockReset();
  get.mockResolvedValue({ data: [] });
});
afterEach(cleanup);

describe("ProjectSettings announcements", () => {
  it("announces archiving", async () => {
    patch.mockResolvedValue({ error: undefined });
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: "Archive" }));

    expect(await screen.findByText("Project archived.")).toBeTruthy();
  });

  it("announces a settings toggle in plain English", async () => {
    patch.mockResolvedValue({ error: undefined });
    renderCard();

    fireEvent.click(
      await screen.findByRole("switch", { name: "Auto-approve agent plans" }),
    );

    expect(await screen.findByText("Enabled Auto-approve agent plans.")).toBeTruthy();
  });

  it("announces a name/description save distinctly from a toggle", async () => {
    patch.mockResolvedValue({ error: undefined });
    renderCard();

    fireEvent.change(await screen.findByDisplayValue("Vision"), {
      target: { value: "Vision v2" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    expect(await screen.findByText("Project settings saved.")).toBeTruthy();
  });

  it("announces deletion before navigating away", async () => {
    del.mockResolvedValue({ error: undefined });
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: "Delete project…" }));
    fireEvent.change(screen.getByLabelText("Type the project name to confirm deletion"), {
      target: { value: "Vision" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Delete this project" }));

    await waitFor(() => expect(del).toHaveBeenCalled());
    expect(await screen.findByText("Deleted project Vision.")).toBeTruthy();
  });
});
