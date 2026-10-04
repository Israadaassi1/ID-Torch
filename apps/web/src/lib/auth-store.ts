"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";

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
  /** Returns a valid access token, refreshing proactively if needed. */
  ensureFreshToken: () => Promise<string | null>;
};

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_URL}/api/v1${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const payload = (await res.json().catch(() => null)) as {
      error?: { message?: string };
    } | null;
    throw new Error(payload?.error?.message ?? `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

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
        const me = await fetch(`${API_URL}/api/v1/me`, {
          headers: { authorization: `Bearer ${tokens.access_token}` },
        });
        if (me.ok) set({ user: (await me.json()) as User });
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

        refreshInFlight ??= (async () => {
          try {
            const tokens = await postJson<TokenPair>("/auth/refresh", {
              refresh_token: get().refreshToken,
            });
            set({
              accessToken: tokens.access_token,
              refreshToken: tokens.refresh_token,
              expiresAt: Date.now() + tokens.expires_in * 1000,
            });
            return tokens.access_token;
          } catch {
            get().logout();
            return null;
          } finally {
            refreshInFlight = null;
          }
        })();
        return refreshInFlight;
      },
    }),
    {
      name: "studio-auth",
      partialize: (s) => ({
        user: s.user,
        refreshToken: s.refreshToken,
      }),
    },
  ),
);
