"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { useAuth } from "@/lib/auth-store";

/** Lands here after the GitHub or Google redirect (FR-1.1). The backend hands
 * tokens back in the URL fragment (never sent to a server, never in a
 * Referer header) rather than a query string — read it once, start the
 * session, then leave no trace of the tokens in the visible URL or history
 * entry by replacing it. */
export default function OAuthCallbackPage() {
  const router = useRouter();

  useEffect(() => {
    const params = new URLSearchParams(window.location.hash.slice(1));
    const access_token = params.get("access_token");
    const refresh_token = params.get("refresh_token");
    const expires_in = Number(params.get("expires_in"));

    if (!access_token || !refresh_token || !expires_in) {
      router.replace("/login?error=oauth_failed");
      return;
    }

    useAuth
      .getState()
      .loginWithTokens({ access_token, refresh_token, expires_in })
      .then(() => router.replace("/"))
      .catch(() => router.replace("/login?error=oauth_failed"));
  }, [router]);

  return (
    <main className="flex min-h-screen items-center justify-center">
      <p className="text-sm text-fg-secondary">Signing you in…</p>
    </main>
  );
}
