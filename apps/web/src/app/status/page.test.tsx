// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

import StatusPage from "./page";

afterEach(() => {
  cleanup();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

function stubApi() {
  const fetched = vi.fn(async (url: string) => {
    new URL(url); // as on the server: a relative URL is an error
    return Response.json({ status: "ok", checks: { postgres: "ok" } });
  });
  vi.stubGlobal("fetch", fetched);
  return fetched;
}

test("a same-origin build asks the API at its internal address", async () => {
  vi.stubEnv("NEXT_PUBLIC_API_URL", "");
  vi.stubEnv("STUDIO_API_INTERNAL_URL", "http://api:8000");
  const fetched = stubApi();

  render(await StatusPage());

  expect(fetched.mock.calls[0][0]).toBe("http://api:8000/api/v1/health/ready");
  expect(screen.queryByText("unreachable")).toBeNull();
  expect(screen.getByText("postgres")).toBeTruthy();
});

test("without an internal address it uses the browser's", async () => {
  vi.stubEnv("NEXT_PUBLIC_API_URL", "http://localhost:9999");
  vi.stubEnv("STUDIO_API_INTERNAL_URL", "");
  const fetched = stubApi();

  render(await StatusPage());

  expect(fetched.mock.calls[0][0]).toBe("http://localhost:9999/api/v1/health/ready");
});
