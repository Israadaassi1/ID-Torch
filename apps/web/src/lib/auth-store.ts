"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { UnavailableError, useConnection } from "@/lib/connection";

export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type User = {
  id: string;
  email: string;
  name: string;
  avatar_url: string | null;
  learning_mode_default: boolean;
};

type TokenPair = {
  access_token: string;
  refresh_token: string;
  expires_in: number;
};

type AuthState = {
  user: User | null;
  accessToken: string | null;
  refreshToken: string | null;
  /** epoch ms when the access token expires */
  expiresAt: number | null;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, name: string) => Promise<void>;
  /** Starts a session from a token pair obtained outside the normal login
   * form — the OAuth callback page's only entry point into the store. */
  loginWithTokens: (tokens: TokenPair) => Promise<void>;
  logout: () => void;
  /** Replace the cached profile, e.g. after PATCH /me. */
  setUser: (user: User) => void;
  /** Returns a valid access token, refreshing proactively if needed. Null means
   * signed out; throws UnavailableError if it can't be renewed for now. */
  ensureFreshToken: () => Promise<string | null>;
};

/** An error answer from the API. */
class Refused extends Error {
  constructor(
    message: string,
    readonly status: number,
    /** Seconds, from Retry-After. */
    readonly retryAfter: number,
  ) {
    super(message);
  }
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/v1${path}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new UnavailableError();
  }
  if (!res.ok) {
    const payload = (await res.json().catch(() => null)) as {
      error?: { message?: string };
    } | null;
    throw new Refused(
      payload?.error?.message ?? `Request failed (${res.status})`,
      res.status,
      Number(res.headers?.get("retry-after")) || 0,
    );
  }
  try {
    return (await res.json()) as T;
  } catch {
    throw new UnavailableError();
  }
}

const STORAGE_KEY = "studio-auth";
/** The longest Retry-After worth waiting out inside one request. */
const SHORT_WAIT_S = 5;
/** After a failed refresh, how long polling requests leave the server alone. */
const COOLDOWN_MS = 2_000;

// Single-flight refresh: concurrent callers await the same promise.
let refreshInFlight: Promise<string | null> | null = null;

export const useAuth = create<AuthState>()(
  persist(
    (set, get) => ({
      user: null,
      accessToken: null,
      refreshToken: null,
      expiresAt: null,

      async login(email, password) {
        const tokens = await postJson<TokenPair>("/auth/login", {
          email,
          password,
        });
        await get().loginWithTokens(tokens);
      },

      async loginWithTokens(tokens) {
        set({
          accessToken: tokens.access_token,
          refreshToken: tokens.refresh_token,
          expiresAt: Date.now() + tokens.expires_in * 1000,
        });
        useConnection.setState({ down: null });
        // Signed in by now, so a lost profile request is not a failed login.
        const me = await fetch(`${API_URL}/api/v1/me`, {
          headers: { authorization: `Bearer ${tokens.access_token}` },
        }).catch(() => null);
        if (me?.ok) set({ user: (await me.json()) as User });
      },

      async register(email, password, name) {
        await postJson("/auth/register", { email, password, name });
        await get().login(email, password);
      },

      logout() {
        const refresh = get().refreshToken;
        if (refresh) {
          // Fire-and-forget server-side revocation.
          void postJson("/auth/logout", { refresh_token: refresh }).catch(
            () => undefined,
          );
        }
        set({ user: null, accessToken: null, refreshToken: null, expiresAt: null });
        useConnection.setState({ down: null });
      },

      setUser(user) {
        set({ user });
      },

      async ensureFreshToken() {
        const { accessToken, refreshToken, expiresAt } = get();
        const fresh =
          accessToken && expiresAt && Date.now() < expiresAt - 30_000;
        if (fresh) return accessToken;
        if (!refreshToken) return null;

        refreshInFlight ??= refreshInTurn().finally(() => {
          refreshInFlight = null;
        });
        return refreshInFlight;
      },
    }),
    {
      name: STORAGE_KEY,
      partialize: (s) => ({
        user: s.user,
        refreshToken: s.refreshToken,
      }),
    },
  ),
);

type Saved = { user: User | null; refreshToken: string | null };

/** What any tab saved last; null when there is no storage to ask. */
async function readSaved(): Promise<Saved | null> {
  const value = await useAuth.persist?.getOptions().storage?.getItem(STORAGE_KEY);
  return (value?.state as Saved | undefined) ?? null;
}

/** Take over what another tab saved. Not `persist.rehydrate()`, which makes the
 * app shell blank while it runs. */
function adopt({ user, refreshToken }: Saved) {
  const sameUser = !!refreshToken && user?.id === useAuth.getState().user?.id;
  useAuth.setState({
    user,
    refreshToken,
    ...(sameUser ? {} : { accessToken: null, expiresAt: null }),
  });
}

/** The refresh token works once, so tabs take turns. */
async function refreshInTurn(): Promise<string | null> {
  if (typeof navigator === "undefined" || !navigator.locks) return refresh();
  return await navigator.locks.request("studio-auth-refresh", refresh);
}

async function refresh(): Promise<string | null> {
  const saved = await readSaved();
  if (saved) adopt(saved);

  const down = useConnection.getState().down;
  if (down && Date.now() < down.retryAt) return stillValid(down.reason);

  let waited = false;
  let caughtUp = false;
  for (;;) {
    const sent = useAuth.getState().refreshToken;
    if (!sent) return null;
    try {
      const tokens = await postJson<TokenPair>("/auth/refresh", { refresh_token: sent });
      // Signed out, or in as someone else, while this was on its way.
      if (useAuth.getState().refreshToken !== sent) return useAuth.getState().accessToken;
      useAuth.setState({
        accessToken: tokens.access_token,
        refreshToken: tokens.refresh_token,
        expiresAt: Date.now() + tokens.expires_in * 1000,
      });
      useConnection.setState({ down: null });
      return tokens.access_token;
    } catch (err) {
      const status = err instanceof Refused ? err.status : 0;
      const retryAfter = err instanceof Refused ? err.retryAfter : 0;

      // Only a 401 says the token is no good: invalid, expired or reused.
      if (status === 401) {
        const latest = await readSaved();
        if (!caughtUp && latest?.refreshToken && latest.refreshToken !== sent) {
          caughtUp = true;
          adopt(latest);
          continue;
        }
        useAuth.getState().logout();
        return null;
      }
      // A 429 did not use the token up, so sending it again is safe. A lost
      // connection might have, so that is left to a later request.
      if (!waited && status === 429 && retryAfter > 0 && retryAfter <= SHORT_WAIT_S) {
        waited = true;
        await new Promise((r) => setTimeout(r, retryAfter * 1000));
        continue;
      }
      const reason =
        status === 429
          ? "Too many requests."
          : status
            ? "The server is having trouble."
            : "Can't reach the server.";
      const retryAt = Date.now() + Math.max(retryAfter * 1000, COOLDOWN_MS);
      useConnection.setState({ down: { reason, retryAt } });
      return stillValid(reason);
    }
  }
}

/** The current access token if it has not actually expired yet. */
function stillValid(reason: string): string {
  const { accessToken, expiresAt } = useAuth.getState();
  if (accessToken && expiresAt && Date.now() < expiresAt) return accessToken;
  throw new UnavailableError(reason);
}

// Follow sign-ins, sign-outs and renewed tokens from other tabs. Without this a
// stale tab would also write its old token back when it next saves.
if (typeof window !== "undefined") {
  window.addEventListener("storage", (e) => {
    if (e.key !== STORAGE_KEY) return;
    void readSaved().then((saved) => saved && adopt(saved));
  });
}
