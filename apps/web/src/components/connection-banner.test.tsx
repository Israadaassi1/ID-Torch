// @vitest-environment jsdom
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api } from "@/lib/api/client";
import { useAuth } from "@/lib/auth-store";
import { UnavailableError, useConnection } from "@/lib/connection";

import { ConnectionBanner } from "./connection-banner";

// Stubbed before the imports: the API client keeps the fetch it was made with.
const fetchMock = vi.hoisted(() => {
  const mock = vi.fn<(input: Request | string) => Promise<Response>>();
  globalThis.fetch = mock as typeof fetch;
  return mock;
});

const session = () =>
  Response.json({ access_token: "AT", refresh_token: "RT2", expires_in: 900 });

beforeEach(() => {
  vi.useFakeTimers();
  fetchMock.mockReset();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  useConnection.setState({ down: null });
});

function renderWith(load: () => Promise<string | null>) {
  function Page() {
    const q = useQuery({ queryKey: ["thing"], retry: false, queryFn: load });
    return <p>{q.data ?? q.error?.message ?? "loading"}</p>;
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <Page />
      <ConnectionBanner />
    </QueryClientProvider>,
  );
}
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

describe("ConnectionBanner", () => {
  it("keeps trying after a reload with the API down, then reloads what failed", async () => {
    let up = false;
    fetchMock.mockImplementation(async () => {
      if (!up) throw new TypeError("Failed to fetch");
      return session();
    });
    // What a reload leaves: the refresh token and nothing else.
    useAuth.setState({ accessToken: null, refreshToken: "RT", expiresAt: null });
    renderWith(() => useAuth.getState().ensureFreshToken());
    await wait(10);
    expect(screen.getByRole("alert").textContent).toBe("Can't reach the server. Retrying…");
    expect(screen.getByText(new UnavailableError().message)).toBeTruthy();

    await wait(5_000); // still down
    expect(screen.getByRole("alert")).toBeTruthy();
    up = true;
    await wait(60_000);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("AT")).toBeTruthy();
    expect(useAuth.getState().refreshToken).toBe("RT2");
  });

  it.each(["unreachable", "failing"])(
    "recovers from an outage while the access token is still good (%s)",
    async (outage) => {
      let up = false;
      fetchMock.mockImplementation(async () => {
        if (up) return Response.json({ name: "Ann" });
        if (outage === "failing") return new Response("oops", { status: 503 });
        throw new TypeError("Failed to fetch");
      });
      useAuth.setState({
        accessToken: "AT",
        refreshToken: "RT",
        expiresAt: Date.now() + 900_000,
      });
      // A 503 answer raises no error from the client, so it is flagged here.
      if (outage === "failing") {
        useConnection.setState({ down: { reason: "Can't reach the server.", retryAt: 0 } });
      }
      renderWith(async () => {
        const { data, error } = await api.GET("/api/v1/me");
        if (error || !data) throw new Error("no answer");
        return data.name;
      });
      await wait(10);
      expect(screen.getByRole("alert")).toBeTruthy();
      const before = fetchMock.mock.calls.length;
      await wait(40_000);
      expect(screen.getByRole("alert")).toBeTruthy();
      expect(fetchMock.mock.calls.length).toBeGreaterThan(before + 1);
      up = true;
      await wait(60_000);
      expect(screen.queryByRole("alert")).toBeNull();
      expect(screen.getByText("Ann")).toBeTruthy();
    },
  );
});
