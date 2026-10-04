// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const get = vi.fn();
const post = vi.fn();
vi.mock("@/lib/api/client", () => ({
  api: { GET: (...a: unknown[]) => get(...a), POST: (...a: unknown[]) => post(...a) },
  errorMessage: (e: unknown) => String(e),
}));

import { ApiKeysCard } from "@/components/api-keys-card";

function renderCard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <ApiKeysCard projectId="p1" />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  get.mockReset();
  post.mockReset();
});
afterEach(cleanup);

describe("ApiKeysCard", () => {
  it("lists existing keys without ever showing a plaintext key", async () => {
    get.mockResolvedValue({
      data: [
        {
          id: "k1",
          name: "laptop",
          created_at: "2026-01-01T00:00:00Z",
          last_used_at: null,
          revoked_at: null,
        },
      ],
    });
    renderCard();

    expect(await screen.findByText("laptop")).toBeTruthy();
    expect(screen.getByText("never used")).toBeTruthy();
    expect(screen.queryByText(/^psa_/)).toBeNull();
  });

  it("shows the plaintext key once, right after creating it", async () => {
    get.mockResolvedValue({ data: [] });
    post.mockResolvedValue({
      data: {
        id: "k2",
        name: "ci",
        created_at: "2026-01-01T00:00:00Z",
        last_used_at: null,
        revoked_at: null,
        key: "psa_abcdef123456",
      },
    });
    renderCard();

    fireEvent.change(await screen.findByPlaceholderText(/name/i), {
      target: { value: "ci" },
    });
    fireEvent.click(screen.getByRole("button", { name: /new key/i }));

    expect(await screen.findByText("psa_abcdef123456")).toBeTruthy();
    expect(screen.getByText("Copy now — shown once.")).toBeTruthy();
    expect(
      await screen.findByText("Created API key ci. Copy it now — it won't be shown again."),
    ).toBeTruthy();
  });

  it("revokes a key and reflects the revoked state after refetch", async () => {
    get
      .mockResolvedValueOnce({
        data: [
          {
            id: "k1",
            name: "laptop",
            created_at: "2026-01-01T00:00:00Z",
            last_used_at: null,
            revoked_at: null,
          },
        ],
      })
      .mockResolvedValueOnce({
        data: [
          {
            id: "k1",
            name: "laptop",
            created_at: "2026-01-01T00:00:00Z",
            last_used_at: null,
            revoked_at: "2026-01-02T00:00:00Z",
          },
        ],
      });
    post.mockResolvedValue({ error: undefined });
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: /revoke/i }));

    await waitFor(() =>
      expect(post).toHaveBeenCalledWith(
        "/api/v1/projects/{project_id}/api-keys/{key_id}/revoke",
        expect.objectContaining({ params: { path: { project_id: "p1", key_id: "k1" } } }),
      ),
    );
    expect(await screen.findByText("revoked")).toBeTruthy();
    expect(await screen.findByText('Revoked API key "laptop".')).toBeTruthy();
  });

  it("surfaces an error from a failed create without crashing", async () => {
    get.mockResolvedValue({ data: [] });
    post.mockResolvedValue({ error: { error: { message: "nope" } } });
    renderCard();

    fireEvent.click(await screen.findByRole("button", { name: /new key/i }));

    await waitFor(() => expect(post).toHaveBeenCalled());
  });
});
