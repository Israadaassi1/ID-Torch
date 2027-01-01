"use client";

import { motion } from "motion/react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";

import { OAuthButtons } from "@/components/oauth-buttons";
import { Button, Card, ErrorText, Input } from "@/components/ui";
import { useAuth } from "@/lib/auth-store";
import { keepTyped } from "@/lib/keep-typed";
import { safeNextPath } from "@/lib/team";

export default function LoginPage() {
  // useSearchParams needs a Suspense boundary or the production build fails.
  return (
    <Suspense>
      <LoginForm />
    </Suspense>
  );
}

const OAUTH_ERRORS = new Map([
  ["oauth_failed", "That sign-in didn't work. Please try again."],
  ["oauth_not_configured", "That sign-in is not set up on this server. Use your email instead."],
]);

function LoginForm() {
  const router = useRouter();
  const search = useSearchParams();
  const next = safeNextPath(search.get("next"));
  const login = useAuth((s) => s.login);
  const [error, setError] = useState<string | null>(
    OAUTH_ERRORS.get(search.get("error") ?? "") ?? null,
  );
  const [busy, setBusy] = useState(false);

  async function submit(form: FormData) {
    setBusy(true);
    setError(null);
    try {
      await login(String(form.get("email")), String(form.get("password")));
      router.push(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center px-6">
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 260, damping: 24 }}
        className="w-full max-w-sm"
      >
        <p className="mb-2 text-center text-sm font-medium tracking-widest text-primary uppercase">
          ID-Torch
        </p>
        <h1 className="mb-8 text-center text-2xl font-semibold text-fg">
          Welcome back
        </h1>
        <Card className="p-6">
          {/* A submit before hydration must not be the browser's own GET, which
              would put the password in the URL. With a function as `action`,
              React holds that submit and replays it once it has hydrated.
              Afterwards onSubmit takes over. */}
          <form
            ref={keepTyped}
            action={(data) => void submit(data)}
            onSubmit={(e) => {
              e.preventDefault();
              void submit(new FormData(e.currentTarget));
            }}
            className="flex flex-col gap-4"
          >
            <Input name="email" type="email" placeholder="Email" required autoFocus />
            <Input
              name="password"
              type="password"
              placeholder="Password"
              required
            />
            <ErrorText>{error}</ErrorText>
            <Button type="submit" disabled={busy}>
              {busy ? "Signing in…" : "Sign in"}
            </Button>
          </form>
          <OAuthButtons />
        </Card>
        <p className="mt-4 text-center text-sm text-fg-secondary">
          No account?{" "}
          <Link
            href={next === "/" ? "/register" : `/register?next=${encodeURIComponent(next)}`}
            className="text-primary hover:underline"
          >
            Create one
          </Link>
        </p>
      </motion.div>
    </main>
  );
}
