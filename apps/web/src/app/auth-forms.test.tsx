// @vitest-environment jsdom
import { act, cleanup, fireEvent, waitFor } from "@testing-library/react";
import { hydrateRoot, type Root } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const login = vi.hoisted(() => vi.fn());
const register = vi.hoisted(() => vi.fn());
const query = vi.hoisted(() => ({ value: "" }));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(query.value),
}));
vi.mock("@/lib/auth-store", () => ({
  API_URL: "",
  useAuth: (select: (s: object) => unknown) => select({ login, register }),
}));

import LoginPage from "./login/page";
import RegisterPage from "./register/page";

let root: Root | undefined;
beforeEach(() => {
  query.value = "";
  login.mockReset().mockRejectedValue(new Error("Wrong password."));
  register.mockReset().mockRejectedValue(new Error("Taken."));
});
afterEach(() => {
  act(() => root?.unmount());
  cleanup();
  document.body.innerHTML = "";
});

/** The server's markup, with its inline scripts run as a browser would. */
function serve(page: React.ReactElement) {
  const container = document.body.appendChild(document.createElement("div"));
  container.innerHTML = renderToString(page);
  for (const script of container.querySelectorAll("script")) window.eval(script.textContent!);
  return container;
}

const field = (name: string) => document.querySelector(`input[name="${name}"]`) as HTMLInputElement;

describe.each([
  ["login", <LoginPage key="l" />, "Sign in", { email: "a@b.co", password: "s3cret-passw0rd!" }],
  [
    "register",
    <RegisterPage key="r" />,
    "Create account",
    { name: "Ann", email: "a@b.co", password: "s3cret-passw0rd!" },
  ],
] as const)("the %s form", (kind, page, label, typed) => {
  const call = () => (kind === "login" ? login : register);
  const sent =
    kind === "login"
      ? ["a@b.co", "s3cret-passw0rd!"]
      : ["a@b.co", "s3cret-passw0rd!", "Ann"];

  const fillAndClick = () => {
    for (const [name, value] of Object.entries(typed)) field(name).value = value;
    const button = [...document.querySelectorAll("button")].find((b) => b.textContent === label)!;
    const submit = new Event("submit", { bubbles: true, cancelable: true });
    Object.defineProperty(submit, "submitter", { value: button });
    act(() => void button.form!.dispatchEvent(submit));
    return submit;
  };

  it("cannot put its fields in the URL when submitted before hydration", () => {
    const form = serve(page).querySelector("form")!;
    // No action and no method is a GET to the current page.
    expect(form.getAttribute("action")).toMatch(/^javascript:/);
    expect(fillAndClick().defaultPrevented).toBe(true);
    expect(call()).not.toHaveBeenCalled();
  });

  it("sends an early click once it has hydrated, keeping what was typed", async () => {
    const container = serve(page);
    fillAndClick();
    await act(async () => {
      root = hydrateRoot(container, page);
    });
    await waitFor(() => expect(call()).toHaveBeenCalledTimes(1));
    expect(call().mock.calls[0]).toEqual(sent);
    await waitFor(() => expect(container.textContent).toMatch(/Wrong password|Taken/));
    expect(field("password").value).toBe(typed.password);
  });

  it("sends once when submitted after hydration", async () => {
    const container = serve(page);
    await act(async () => {
      root = hydrateRoot(container, page);
    });
    for (const [name, value] of Object.entries(typed)) field(name).value = value;
    fireEvent.click(container.querySelector('button[type="submit"]')!);
    await waitFor(() => expect(call()).toHaveBeenCalled());
    await act(async () => {});
    expect(call().mock.calls).toEqual([sent]);
    expect(field("password").value).toBe(typed.password);
  });

  it("offers Google and GitHub, marked with this browser's secret", async () => {
    const container = serve(page);
    await act(async () => {
      root = hydrateRoot(container, page);
    });
    const client = localStorage.getItem("studio-oauth-client");
    expect(client).toMatch(/^[0-9a-f]{32}$/);
    const links = [...container.querySelectorAll<HTMLAnchorElement>('a[href*="/oauth/"]')];
    expect(links.map((a) => [a.textContent, a.getAttribute("href")])).toEqual([
      ["Continue with Google", `/api/v1/auth/oauth/google/login?client=${client}`],
      ["Continue with GitHub", `/api/v1/auth/oauth/github/login?client=${client}`],
    ]);
  });
});

describe("coming back from a provider", () => {
  it.each([
    ["oauth_failed", /didn.t work/],
    ["oauth_not_configured", /not set up on this server/],
  ])("explains %s", (code, message) => {
    query.value = `error=${code}`;
    expect(serve(<LoginPage />).textContent).toMatch(message);
  });

  it("ignores an unknown error", () => {
    query.value = "error=constructor";
    expect(serve(<LoginPage />).textContent).not.toMatch(/sign-in/);
  });
});
