"use client";

import { motion } from "motion/react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";

import { Button, Card, ErrorText, Input } from "@/components/ui";
import { useAuth } from "@/lib/auth-store";
import { safeNextPath } from "@/lib/team";

export default function LoginPage() {
  // useSearchParams needs a Suspense boundary or the production build fails.
  return (
    <Suspense>
      <LoginForm />
    </Suspense>
  );
}

function LoginForm() {
  const router = useRouter();
  const search = useSearchParams();
  const next = safeNextPath(search.get("next"));
  const login = useAuth((s) => s.login);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function onSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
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
          PyTorch Studio AI
        </p>
        <h1 className="mb-8 text-center text-2xl font-semibold text-fg">
          Welcome back
        </h1>
        <Card className="p-6">
          <form onSubmit={onSubmit} className="flex flex-col gap-4">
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
