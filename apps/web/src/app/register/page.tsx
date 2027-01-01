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
          <OAuthButtons />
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
