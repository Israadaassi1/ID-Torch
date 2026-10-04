// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useAuth } from "@/lib/auth-store";

function okRefresh() {
  return {
    ok: true,
    json: async () => ({ access_token: "NEW", refresh_token: "RT2", expires_in: 900 }),
  };
}

beforeEach(() => {
  useAuth.setState({ user: null, accessToken: null, refreshToken: null, expiresAt: null });
});
afterEach(() => vi.unstubAllGlobals());

describe("useAuth.ensureFreshToken", () => {
  it("returns the current token without refreshing when it is still fresh", async () => {
    useAuth.setState({ accessToken: "AT", refreshToken: "RT", expiresAt: Date.now() + 60_000 });
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    expect(await useAuth.getState().ensureFreshToken()).toBe("AT");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("refreshes exactly once for concurrent callers when the token is stale", async () => {
    // expiresAt inside the 30s freshness buffer → treated as stale.
    useAuth.setState({ accessToken: "old", refreshToken: "RT", expiresAt: Date.now() + 5_000 });
    const fetchMock = vi.fn(async () => okRefresh());
    vi.stubGlobal("fetch", fetchMock);

    const [a, b] = await Promise.all([
      useAuth.getState().ensureFreshToken(),
      useAuth.getState().ensureFreshToken(),
    ]);

    expect(fetchMock).toHaveBeenCalledTimes(1); // single-flight, not two refreshes
    expect([a, b]).toEqual(["NEW", "NEW"]);
    expect(useAuth.getState().accessToken).toBe("NEW");
    expect(useAuth.getState().refreshToken).toBe("RT2");
  });

  it("returns null when there is no refresh token", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    expect(await useAuth.getState().ensureFreshToken()).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("logs out when the refresh request fails", async () => {
    useAuth.setState({ accessToken: "old", refreshToken: "RT", expiresAt: Date.now() + 5_000 });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: false, status: 401, json: async () => null })),
    );

    expect(await useAuth.getState().ensureFreshToken()).toBeNull();
    expect(useAuth.getState().refreshToken).toBeNull();
    expect(useAuth.getState().accessToken).toBeNull();
  });
});

describe("useAuth.loginWithTokens", () => {
  it("stores the tokens and fetches the profile (FR-1.1, OAuth hand-off)", async () => {
    const me = { id: "u1", email: "a@b.co", name: "A", avatar_url: null, learning_mode_default: false };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: true, json: async () => me })),
    );

    await useAuth
      .getState()
      .loginWithTokens({ access_token: "AT", refresh_token: "RT", expires_in: 900 });

    expect(useAuth.getState().accessToken).toBe("AT");
    expect(useAuth.getState().refreshToken).toBe("RT");
    expect(useAuth.getState().user).toEqual(me);
  });

  it("stores the tokens even if the profile fetch fails, without throwing", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 401 })));

    await useAuth
      .getState()
      .loginWithTokens({ access_token: "AT", refresh_token: "RT", expires_in: 900 });

    expect(useAuth.getState().accessToken).toBe("AT");
    expect(useAuth.getState().user).toBeNull();
  });
});

describe("useAuth.setUser", () => {
  it("replaces the cached profile, e.g. after the learning-mode toggle", () => {
    const base = {
      id: "u1",
      email: "a@b.co",
      name: "A",
      avatar_url: null,
      learning_mode_default: false,
    };
    useAuth.setState({ user: base });
    useAuth.getState().setUser({ ...base, learning_mode_default: true });
    expect(useAuth.getState().user?.learning_mode_default).toBe(true);
  });
});
