// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { errorMessage } from "@/lib/api/client";

/** A server with rotating refresh tokens that revokes everything on reuse. */
function rotatingServer() {
  const server = {
    valid: new Set(["RT1"]),
    seen: 0,
    reused: false,
    calls: [] as string[],
    fetch: async (url: string, init?: { body?: string }) => {
      if (!url.endsWith("/auth/refresh")) return new Response(null, { status: 204 });
      const sent = (JSON.parse(init!.body!) as { refresh_token: string }).refresh_token;
      server.calls.push(sent);
      await new Promise((r) => setTimeout(r, 5));
      if (!server.valid.delete(sent)) {
        server.reused = true;
        server.valid.clear();
        return refusal(401, "auth.refresh_reused");
      }
      const next = `RT${++server.seen + 1}`;
      server.valid.add(next);
      return Response.json({ access_token: `AT-${next}`, refresh_token: next, expires_in: 900 });
    },
  };
  return server;
}

const refusal = (status: number, code: string, headers: Record<string, string> = {}) =>
  Response.json({ error: { code, message: code } }, { status, headers });
const ok = () => Response.json({ access_token: "NEW", refresh_token: "RT2", expires_in: 900 });

/** Each call is its own tab: fresh modules, same localStorage. */
async function openTab() {
  vi.resetModules();
  const { useAuth } = await import("@/lib/auth-store");
  const { useConnection } = await import("@/lib/connection");
  return { useAuth, useConnection };
}

/** A tab whose access token is 5s from expiring unless told otherwise. */
async function signedIn(expiresIn = 5_000) {
  const tab = await openTab();
  tab.useAuth.setState({
    user: null,
    accessToken: "OLD",
    refreshToken: "RT1",
    expiresAt: Date.now() + expiresIn,
  });
  return tab;
}

beforeEach(() => localStorage.clear());
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("a refresh that fails", () => {
  it.each(["auth.invalid_token", "auth.token_expired", "auth.refresh_reused"])(
    "signs out on %s",
    async (code) => {
      vi.stubGlobal("fetch", vi.fn(async () => refusal(401, code)));
      const { useAuth } = await signedIn();
      expect(await useAuth.getState().ensureFreshToken()).toBeNull();
      expect(useAuth.getState().refreshToken).toBeNull();
    },
  );

  it.each([
    ["a 429", async () => refusal(429, "rate_limited"), "Too many requests."],
    ["a 500", async () => new Response("oops", { status: 500 }), "The server is having trouble."],
    [
      "a dropped network",
      async () => Promise.reject(new TypeError("Failed to fetch")),
      "Can't reach the server.",
    ],
  ])("keeps the session on %s, and says why", async (_, answer, reason) => {
    const fetchMock = vi.fn(answer);
    vi.stubGlobal("fetch", fetchMock);
    const { useAuth, useConnection } = await signedIn(-1);
    const failure = await useAuth
      .getState()
      .ensureFreshToken()
      .catch((e: unknown) => e);
    expect(errorMessage(failure)).toBe(`${reason} Try again shortly.`);
    expect(useAuth.getState().refreshToken).toBe("RT1");
    expect(useConnection.getState().down?.reason).toBe(reason);
    // Requests right after it don't hammer the server.
    await expect(useAuth.getState().ensureFreshToken()).rejects.toThrow(reason);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("uses an access token that has not expired yet", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => refusal(500, "x")));
    const { useAuth } = await signedIn(5_000);
    expect(await useAuth.getState().ensureFreshToken()).toBe("OLD");
  });

  it("waits out a short Retry-After once", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(refusal(429, "x", { "retry-after": "1" }))
      .mockResolvedValueOnce(ok());
    vi.stubGlobal("fetch", fetchMock);
    const { useAuth } = await signedIn();
    vi.useFakeTimers();
    const token = useAuth.getState().ensureFreshToken();
    await vi.advanceTimersByTimeAsync(1_000);
    expect(await token).toBe("NEW");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("does not wait out a long one, and leaves the server alone until it passes", async () => {
    const fetchMock = vi.fn(async () => refusal(429, "x", { "retry-after": "60" }));
    vi.stubGlobal("fetch", fetchMock);
    const { useAuth, useConnection } = await signedIn(-1);
    await expect(useAuth.getState().ensureFreshToken()).rejects.toThrow("Too many requests.");
    expect(useConnection.getState().down!.retryAt).toBeGreaterThan(Date.now() + 50_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("two tabs", () => {
  /** Web Locks, which jsdom lacks: one holder at a time. */
  function stubLocks() {
    let queue: Promise<unknown> = Promise.resolve();
    Object.defineProperty(navigator, "locks", {
      configurable: true,
      value: {
        request: (_: string, work: () => Promise<unknown>) => {
          const run = queue.then(work);
          queue = run.catch(() => undefined);
          return run;
        },
      },
    });
  }
  afterEach(() => {
    delete (navigator as { locks?: unknown }).locks;
  });

  async function twoTabs() {
    const server = rotatingServer();
    vi.stubGlobal("fetch", server.fetch);
    const a = await signedIn();
    const b = await openTab();
    b.useAuth.setState({ accessToken: "OLD", refreshToken: "RT1", expiresAt: Date.now() + 5_000 });
    return { server, a, b };
  }

  it("refreshing at once do not look like reuse", async () => {
    stubLocks();
    const { server, a, b } = await twoTabs();
    const tokens = await Promise.all([
      a.useAuth.getState().ensureFreshToken(),
      b.useAuth.getState().ensureFreshToken(),
    ]);
    expect(server.reused).toBe(false);
    expect(tokens).toEqual(["AT-RT2", "AT-RT3"]);
  });

  it("a tab left behind refreshes with the newest token", async () => {
    const { server, a, b } = await twoTabs();
    await a.useAuth.getState().ensureFreshToken();
    // Tab B's memory still says RT1.
    expect(await b.useAuth.getState().ensureFreshToken()).toBe("AT-RT3");
    expect(server.calls).toEqual(["RT1", "RT2"]);
  });

  it("does not write an old token back after the other tab rotated it", async () => {
    const { a, b } = await twoTabs();
    await a.useAuth.getState().ensureFreshToken();
    window.dispatchEvent(new StorageEvent("storage", { key: "studio-auth" }));
    await vi.waitFor(() => expect(b.useAuth.getState().refreshToken).toBe("RT2"));
    b.useAuth.getState().setUser({
      id: "u1",
      email: "a@b.co",
      name: "A",
      avatar_url: null,
      learning_mode_default: true,
    });
    expect(localStorage.getItem("studio-auth")).toContain("RT2");
  });

  it("follows a sign-out made in the other tab without calling the API", async () => {
    const { server, a, b } = await twoTabs();
    a.useAuth.getState().logout();
    expect(await b.useAuth.getState().ensureFreshToken()).toBeNull();
    expect(server.calls).toEqual([]);
  });
});

describe("signing in", () => {
  it.each(["login", "register"] as const)("%s explains a network failure", async (how) => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const { useAuth } = await openTab();
    await expect(useAuth.getState()[how]("a@b.co", "pw", "A")).rejects.toThrow(
      "Can't reach the server. Try again shortly.",
    );
  });

  it("still succeeds if only the profile request is lost", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValueOnce(ok()).mockRejectedValueOnce(new TypeError("Failed to fetch")),
    );
    const { useAuth } = await openTab();
    await useAuth.getState().login("a@b.co", "pw");
    expect(useAuth.getState().refreshToken).toBe("RT2");
  });

  it("explains a network failure on any other request", async () => {
    vi.resetModules();
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const { api, errorMessage: message } = await import("@/lib/api/client");
    const failure = await api.GET("/api/v1/me").catch((e: unknown) => e);
    expect(message(failure)).toBe("Can't reach the server. Try again shortly.");
  });
});
