// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const replace = vi.hoisted(() => vi.fn());
const loginWithTokens = vi.hoisted(() => vi.fn());
const router = vi.hoisted(() => ({ replace }));

vi.mock("next/navigation", () => ({ useRouter: () => router }));
vi.mock("@/lib/auth-store", () => ({ useAuth: { getState: () => ({ loginWithTokens }) } }));

import OAuthCallbackPage from "./page";

const TOKENS = "#access_token=AT&refresh_token=RT&expires_in=900";

beforeEach(() => {
  replace.mockReset();
  loginWithTokens.mockReset().mockResolvedValue(undefined);
});
afterEach(cleanup);

it("goes straight into the app", async () => {
  window.location.hash = TOKENS;
  render(<OAuthCallbackPage />);
  await waitFor(() => expect(replace).toHaveBeenCalledWith("/"));
  expect(loginWithTokens).toHaveBeenCalledWith({
    access_token: "AT",
    refresh_token: "RT",
    expires_in: 900,
  });
});

it("says so when the password was removed, and clears the tokens from the address", async () => {
  window.location.hash = `${TOKENS}&password_removed=1`;
  render(<OAuthCallbackPage />);
  await screen.findByText(/we removed the password/);
  expect(window.location.hash).toBe("");
  expect(replace).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(replace).toHaveBeenCalledWith("/");
});
