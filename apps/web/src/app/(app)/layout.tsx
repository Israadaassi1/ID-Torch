"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useMutation } from "@tanstack/react-query";

import { AgentPanel } from "@/components/agent-panel";
import { PresenceDots } from "@/components/presence";
import { api } from "@/lib/api/client";
import { useAuth } from "@/lib/auth-store";
import { loginHref } from "@/lib/team";

/** Project-scoped items activate once the user is inside a project. */
type RailHref = (projectId: string) => string;

const RAIL: readonly {
  label: string;
  icon: string;
  href: RailHref | null;
  global: boolean;
}[] = [
  { label: "Home", icon: "◇", href: () => "/", global: true },
  { label: "Data", icon: "▤", href: (pid: string) => `/p/${pid}/data`, global: false },
  { label: "Models", icon: "◈", href: (pid: string) => `/p/${pid}/models`, global: false },
  { label: "Train", icon: "▲", href: (pid: string) => `/p/${pid}/train`, global: false },
  { label: "Runs", icon: "≣", href: (pid: string) => `/p/${pid}/experiments`, global: false },
  { label: "Tune", icon: "⚙", href: (pid: string) => `/p/${pid}/tune`, global: false },
  { label: "Deploy", icon: "↗", href: (pid: string) => `/p/${pid}/deploy`, global: false },
  { label: "Docs", icon: "❒", href: (pid: string) => `/p/${pid}/docs`, global: false },
];

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const router = useRouter();
  const pathname = usePathname();
  const { user, refreshToken, logout, setUser } = useAuth();
  const learning = user?.learning_mode_default ?? false;
  const toggleLearning = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.PATCH("/api/v1/me", {
        body: { learning_mode_default: !learning },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: setUser,
  });
  const [agentOpen, setAgentOpen] = useState(true);
  // An explicit sign-out goes to plain /login, not /login?next=<current page>.
  const signedOut = useRef(false);
  // The AI panel is project-scoped — omnipresent inside a project.
  const projectId = pathname.match(/^\/p\/([^/]+)/)?.[1] ?? null;
  // Avoid a hydration flash: zustand-persist rehydrates after first render.
  const hydrated = useSyncExternalStore(
    (onChange) => useAuth.persist.onFinishHydration(onChange),
    () => useAuth.persist.hasHydrated(),
    () => false,
  );

  useEffect(() => {
    if (hydrated && !refreshToken && !signedOut.current) router.replace(loginHref(pathname));
  }, [hydrated, refreshToken, router, pathname]);

  if (!hydrated || !refreshToken) return null;

  return (
    <div className="flex h-screen flex-col">
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-white/8 bg-surface/60 px-4 backdrop-blur">
        <Link href="/" className="flex items-center gap-2">
          <span className="text-primary">◆</span>
          <span className="text-sm font-semibold tracking-wide text-fg">
            PyTorch Studio AI
          </span>
        </Link>
        <div className="flex items-center gap-3">
          {projectId && <PresenceDots projectId={projectId} />}
          {projectId && (
            <button
              onClick={() => setAgentOpen((v) => !v)}
              title="Toggle AI panel"
              className={`rounded-md px-2 py-1 text-sm transition-colors ${
                agentOpen ? "text-primary" : "text-fg-muted hover:text-fg"
              }`}
            >
              ✦ AI
            </button>
          )}
          <button
            onClick={() => toggleLearning.mutate()}
            disabled={toggleLearning.isPending}
            aria-pressed={learning}
            title="Learning mode: explain layers and concepts as you build"
            className={`rounded-md px-2 py-1 text-sm transition-colors ${
              learning ? "bg-accent/15 text-accent" : "text-fg-muted hover:text-fg"
            }`}
          >
            ◎ Learn
          </button>
          <span className="text-sm text-fg-secondary">{user?.name}</span>
          <button
            onClick={() => {
              signedOut.current = true;
              logout();
              router.replace("/login");
            }}
            className="rounded-md px-2 py-1 text-sm text-fg-muted transition-colors hover:bg-white/5 hover:text-fg"
          >
            Sign out
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <nav className="flex w-16 shrink-0 flex-col items-center gap-1 border-r border-white/8 bg-surface/40 py-4">
          {RAIL.map((item) => {
            const projectId = pathname.match(/^\/p\/([^/]+)/)?.[1] ?? null;
            const href = item.href
              ? item.global
                ? item.href("")
                : projectId
                  ? item.href(projectId)
                  : null
              : null;
            if (!href) {
              const reason = item.href
                ? "open a project first"
                : "coming in a later phase";
              return (
                <div
                  key={item.label}
                  title={`${item.label} — ${reason}`}
                  className="flex size-11 cursor-not-allowed flex-col items-center justify-center rounded-lg text-lg text-fg-muted/40"
                >
                  <span aria-hidden>{item.icon}</span>
                  <span className="text-[9px]">{item.label}</span>
                </div>
              );
            }
            return (
              <Link
                key={item.label}
                href={href}
                title={item.label}
                className={`flex size-11 flex-col items-center justify-center rounded-lg text-lg transition-colors ${
                  pathname === href
                    ? "bg-primary/15 text-primary"
                    : "text-fg-muted hover:bg-white/5 hover:text-fg"
                }`}
              >
                <span aria-hidden>{item.icon}</span>
                <span className="text-[9px]">{item.label}</span>
              </Link>
            );
          })}
        </nav>
        <main className="flex-1 overflow-y-auto overflow-x-hidden p-6">{children}</main>
        {projectId && agentOpen && (
          <aside className="w-100 shrink-0 overflow-hidden border-l border-white/8 bg-surface/40">
            <AgentPanel projectId={projectId} />
          </aside>
        )}
      </div>
    </div>
  );
}
