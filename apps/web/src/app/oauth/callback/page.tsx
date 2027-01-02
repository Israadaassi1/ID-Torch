"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { Button, Card } from "@/components/ui";
import { useAuth } from "@/lib/auth-store";
import { forgetOauthClient, isOauthClient } from "@/lib/oauth-client";

/** Lands here after the GitHub or Google redirect (FR-1.1). The backend hands
 * tokens back in the URL fragment (never sent to a server, never in a
 * Referer header) rather than a query string — read it once, start the
 * session, then leave no trace of the tokens in the visible URL or history
 * entry by replacing it. */
export default function OAuthCallbackPage() {
  const router = useRouter();
  const [passwordRemoved, setPasswordRemoved] = useState(false);

  useEffect(() => {
    const params = new URLSearchParams(window.location.hash.slice(1));
    const access_token = params.get("access_token");
    const refresh_token = params.get("refresh_token");
    const expires_in = Number(params.get("expires_in"));

    if (!access_token || !refresh_token || !expires_in || !isOauthClient(params.get("client"))) {
      router.replace("/login?error=oauth_failed");
      return;
    }

    useAuth
      .getState()
      .loginWithTokens({ access_token, refresh_token, expires_in })
      .then(() => {
        forgetOauthClient();
        if (!params.has("password_removed")) return router.replace("/");
        window.history.replaceState(null, "", window.location.pathname);
        setPasswordRemoved(true);
      })
      .catch(() => router.replace("/login?error=oauth_failed"));
  }, [router]);

  if (passwordRemoved)
    return (
      <main className="flex min-h-screen items-center justify-center px-6">
        <Card className="max-w-md p-6">
          <h1 className="mb-3 text-lg font-semibold text-fg">You&apos;re signed in, without a password</h1>
          <p className="mb-5 text-sm text-fg-secondary">
            This account had a password, but nobody had confirmed that the email belongs to them. You
            just did, so we removed the password, signed out every other device and turned off the
            account&apos;s API keys. From now on, sign in the way you just did. If you didn&apos;t
            create this account yourself, check its projects and their members.
          </p>
          <Button onClick={() => router.replace("/")}>Continue</Button>
        </Card>
      </main>
    );

  return (
    <main className="flex min-h-screen items-center justify-center">
      <p className="text-sm text-fg-secondary">Signing you in…</p>
    </main>
  );
}
