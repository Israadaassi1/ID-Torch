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

const PROJECT: {
  id: string;
  name: string;
  description: string | null;
  archived_at: string | null;
  settings: {
    auto_approve_agent: boolean;
    require_prod_approval: boolean;
    quota_ai_tokens_per_day: number | null;
    quota_storage_bytes: number | null;
    quota_training_minutes_per_day: number | null;
  };
} = {
  id: "p1",
  name: "Vision",
  description: null,
  archived_at: null,
  settings: {
    auto_approve_agent: false,
    require_prod_approval: false,
    quota_ai_tokens_per_day: null,
    quota_storage_bytes: null,
    quota_training_minutes_per_day: null,
  },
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

  it("saves a typed AI token quota as a number, blank quotas as null", async () => {
    patch.mockResolvedValue({ error: undefined });
    renderCard();

    const inputs = await screen.findAllByPlaceholderText("Unlimited");
    fireEvent.change(inputs[0], { target: { value: "50000" } });
    fireEvent.click(screen.getByRole("button", { name: "Save quotas" }));

    await waitFor(() =>
      expect(patch).toHaveBeenCalledWith(
        "/api/v1/projects/{project_id}/settings",
        expect.objectContaining({
          body: { quota_ai_tokens_per_day: 50000 },
        }),
      ),
    );
  });

  it("announces clearing a quota back to unlimited", async () => {
    patch.mockResolvedValue({ error: undefined });
    renderCard({
      ...PROJECT,
      settings: { ...PROJECT.settings, quota_training_minutes_per_day: 60 },
    });

    const inputs = await screen.findAllByPlaceholderText("Unlimited");
    fireEvent.change(inputs[2], { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Save quotas" }));

    expect(
      await screen.findByText("Cleared Training-time quota/day (now unlimited)."),
    ).toBeTruthy();
  });

  it("shows today's usage against the configured quota", async () => {
    get.mockImplementation((path: string) =>
      path.endsWith("/usage")
        ? Promise.resolve({
            data: {
              ai_tokens_per_day: { used: 12345, quota: null },
              storage_bytes: { used: 2 * 1024 ** 3, quota: null },
              training_minutes_per_day: { used: 42, quota: null },
            },
          })
        : Promise.resolve({ data: [] }),
    );
    renderCard();

    expect(await screen.findByText("12,345 used today")).toBeTruthy();
    expect(await screen.findByText("2.00 GB used today")).toBeTruthy();
  });
});
