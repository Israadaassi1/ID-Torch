// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
const post = vi.fn();
const patch = vi.fn();
const del = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: {
    GET: (...a: unknown[]) => get(...a),
    POST: (...a: unknown[]) => post(...a),
    PATCH: (...a: unknown[]) => patch(...a),
    DELETE: (...a: unknown[]) => del(...a),
  },
  errorMessage: (e: unknown) => String(e),
}));
vi.mock("@/lib/auth-store", () => ({
  useAuth: (selector: (s: { user: { id: string } }) => unknown) =>
    selector({ user: { id: "me1" } }),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));

import { TeamCard } from "@/components/team-card";

const MEMBERS = [
  { user_id: "me1", email: "me@example.com", name: "Me", role: "owner" },
  { user_id: "u2", email: "ada@example.com", name: "Ada", role: "editor" },
];

function renderCard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TeamCard projectId="p1" myRole="owner" />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  get.mockReset();
  post.mockReset();
  patch.mockReset();
  del.mockReset();
  get.mockResolvedValue({ data: MEMBERS });
});
afterEach(cleanup);

describe("TeamCard announcements", () => {
  it("announces a sent invitation", async () => {
    post.mockResolvedValue({ data: { email: "new@example.com", token: "psi_abc" } });
    renderCard();

    fireEvent.change(await screen.findByPlaceholderText(/teammate@example.com/i), {
      target: { value: "new@example.com" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^invite$/i }));

    expect(await screen.findByText("Invitation sent to new@example.com.")).toBeTruthy();
  });

  it("announces a role change by the member's name", async () => {
    patch.mockResolvedValue({ error: undefined });
    renderCard();

    const select = await screen.findByLabelText("Role for Ada");
    fireEvent.change(select, { target: { value: "viewer" } });

    expect(await screen.findByText("Ada is now viewer.")).toBeTruthy();
  });

  it("announces a member removal by name", async () => {
    del.mockResolvedValue({ error: undefined });
    vi.spyOn(window, "confirm").mockReturnValue(true);
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: "Remove Ada" }));

    await waitFor(() => expect(del).toHaveBeenCalled());
    expect(await screen.findByText("Removed Ada.")).toBeTruthy();
  });
});
