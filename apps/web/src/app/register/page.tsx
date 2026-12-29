"use client";

import { motion } from "motion/react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";

import { Button, Card, ErrorText, Input } from "@/components/ui";
import { API_URL, useAuth } from "@/lib/auth-store";
import { keepTyped } from "@/lib/keep-typed";
import { safeNextPath } from "@/lib/team";

export default function RegisterPage() {
  // useSearchParams needs a Suspense boundary or the production build fails.
  return (
    <Suspense>
      <RegisterForm />
    </Suspense>
  );
}

function RegisterForm() {
  const router = useRouter();
  const search = useSearchParams();
  const next = safeNextPath(search.get("next"));
  const register = useAuth((s) => s.register);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(form: FormData) {
    setBusy(true);
    setError(null);
    try {
      await register(
        String(form.get("email")),
        String(form.get("password")),
        String(form.get("name")),
      );
      router.push(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Registration failed.");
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
          Create your account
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
            <Input name="name" placeholder="Your name" required autoFocus />
            <Input name="email" type="email" placeholder="Email" required />
            <Input
              name="password"
              type="password"
              placeholder="Password (10+ characters)"
              minLength={10}
              required
            />
            <ErrorText>{error}</ErrorText>
            <Button type="submit" disabled={busy}>
              {busy ? "Creating…" : "Create account"}
            </Button>
          </form>
          <div className="my-4 flex items-center gap-2 text-xs text-fg-muted">
            <span className="h-px flex-1 bg-white/10" />
            or
            <span className="h-px flex-1 bg-white/10" />
          </div>
          <a
            href={`${API_URL}/api/v1/auth/oauth/github/login`}
            className="flex items-center justify-center gap-2 rounded-lg border border-white/10 bg-elevated px-4 py-2.5 text-sm text-fg hover:bg-white/5"
          >
            Continue with GitHub
          </a>
        </Card>
        <p className="mt-4 text-center text-sm text-fg-secondary">
          Already registered?{" "}
          <Link
            href={next === "/" ? "/login" : `/login?next=${encodeURIComponent(next)}`}
            className="text-primary hover:underline"
          >
            Sign in
          </Link>
        </p>
      </motion.div>
    </main>
  );
}
