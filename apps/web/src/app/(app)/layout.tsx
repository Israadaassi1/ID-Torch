"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useSyncExternalStore } from "react";

import { useAuth } from "@/lib/auth-store";

const RAIL = [
  { href: "/", label: "Home", icon: "◇", ready: true },
  { href: "/data", label: "Data", icon: "▤", ready: false },
  { href: "/models", label: "Models", icon: "◈", ready: false },
  { href: "/train", label: "Train", icon: "▲", ready: false },
  { href: "/deploy", label: "Deploy", icon: "↗", ready: false },
];

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const pathname = usePathname();
  const { user, refreshToken, logout } = useAuth();
  // Avoid a hydration flash: zustand-persist rehydrates after first render.
  const hydrated = useSyncExternalStore(
    (onChange) => useAuth.persist.onFinishHydration(onChange),
    () => useAuth.persist.hasHydrated(),
    () => false,
  );

  useEffect(() => {
    if (hydrated && !refreshToken) router.replace("/login");
  }, [hydrated, refreshToken, router]);

  if (!hydrated || !refreshToken) return null;

  return (
    <div className="flex min-h-screen flex-col">
      <header className="flex h-14 items-center justify-between border-b border-white/8 bg-surface/60 px-4 backdrop-blur">
        <Link href="/" className="flex items-center gap-2">
          <span className="text-primary">◆</span>
          <span className="text-sm font-semibold tracking-wide text-fg">
            PyTorch Studio AI
          </span>
        </Link>
        <div className="flex items-center gap-3">
          <span className="text-sm text-fg-secondary">{user?.name}</span>
          <button
            onClick={() => {
              logout();
              router.replace("/login");
            }}
            className="rounded-md px-2 py-1 text-sm text-fg-muted transition-colors hover:bg-white/5 hover:text-fg"
          >
            Sign out
          </button>
        </div>
      </header>

      <div className="flex flex-1">
        <nav className="flex w-16 flex-col items-center gap-1 border-r border-white/8 bg-surface/40 py-4">
          {RAIL.map((item) =>
            item.ready ? (
              <Link
                key={item.label}
                href={item.href}
                title={item.label}
                className={`flex size-11 flex-col items-center justify-center rounded-lg text-lg transition-colors ${
                  pathname === item.href
                    ? "bg-primary/15 text-primary"
                    : "text-fg-muted hover:bg-white/5 hover:text-fg"
                }`}
              >
                <span aria-hidden>{item.icon}</span>
                <span className="text-[9px]">{item.label}</span>
              </Link>
            ) : (
              <div
                key={item.label}
                title={`${item.label} — coming in a later phase`}
                className="flex size-11 cursor-not-allowed flex-col items-center justify-center rounded-lg text-lg text-fg-muted/40"
              >
                <span aria-hidden>{item.icon}</span>
                <span className="text-[9px]">{item.label}</span>
              </div>
            ),
          )}
        </nav>
        <main className="flex-1 overflow-x-hidden p-6">{children}</main>
      </div>
    </div>
  );
}
