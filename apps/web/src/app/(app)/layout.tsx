"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";

import { AgentPanel } from "@/components/agent-panel";
import { CommandPalette } from "@/components/command-palette";
import { ConnectionBanner } from "@/components/connection-banner";
import { PresenceDots } from "@/components/presence";
import { Tour } from "@/components/tour";
import { api } from "@/lib/api/client";
import { useAgentInbox } from "@/lib/agent-inbox";
import { summarizeAlerts } from "@/lib/alerts";
import { useAuth } from "@/lib/auth-store";
import { PROJECT_SECTIONS, projectIdFromPath, sectionFromPath, sectionHref } from "@/lib/nav";
import { isPaletteShortcut } from "@/lib/palette";
import { loginHref } from "@/lib/team";
import { hasSeenTour, markTourSeen } from "@/lib/tour";
import { studioSocket } from "@/lib/ws";

/** Below Tailwind's `lg`, where the AI panel is an overlay instead of docked.
 * Drives behaviour and ARIA only; layout is all CSS. */
const NARROW = "(width < 64rem)";

function watchNarrow(onChange: () => void) {
  const query = window.matchMedia(NARROW);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

/** Project-scoped items activate once the user is inside a project. */
type RailHref = (projectId: string) => string;

const RAIL: readonly {
  label: string;
  icon: string;
  href: RailHref;
  global: boolean;
  segment: string;
}[] = [
  { label: "Home", icon: "◇", href: () => "/", global: true, segment: "" },
  ...PROJECT_SECTIONS.map((section) => ({
    segment: section.segment,
    label: section.label,
    icon: section.icon,
    href: (pid: string) => sectionHref(pid, section.segment),
    global: false,
  })),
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
  const agentOpen = useAgentInbox((s) => s.panelOpen);
  const togglePanel = useAgentInbox((s) => s.togglePanel);
  // On a narrow screen the panel is an overlay with its own open state, closed by
  // default, so it never touches the desktop `panelOpen` choice.
  const isNarrow = useSyncExternalStore(
    watchNarrow,
    () => window.matchMedia(NARROW).matches,
    () => false,
  );
  const [sheetOpen, setSheetOpen] = useState(false);
  const [sheetPath, setSheetPath] = useState(pathname);
  if (sheetPath !== pathname) {
    setSheetPath(pathname);
    setSheetOpen(false);
  }
  // Widening past `lg` drops the overlay rather than bringing it back later.
  if (!isNarrow && sheetOpen) setSheetOpen(false);
  const agentButtonRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const wasSheetOpen = useRef(false);
  const [palette, setPalette] = useState<"all" | "projects" | null>(null);
  const [showTour, setShowTour] = useState(false);
  // An explicit sign-out goes to plain /login, not /login?next=<current page>.
  const signedOut = useRef(false);
  const mainRef = useRef<HTMLElement>(null);
  // The AI panel is project-scoped — omnipresent inside a project.
  const projectId = projectIdFromPath(pathname);
  const sheetActive = !!projectId && isNarrow && sheetOpen;
  const panelVisible = isNarrow ? sheetOpen : agentOpen;
  const toggleAgent = () => (isNarrow ? setSheetOpen((open) => !open) : togglePanel());
  // Open alerts show as a badge on Deploy, where they are handled. The key and
  // shape match the Deploy page's query, so the cache is shared.
  const alerts = useQuery({
    queryKey: ["alerts", projectId],
    enabled: !!projectId,
    refetchInterval: 60_000,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}/alerts", {
        params: { path: { project_id: projectId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  const alertBadge = summarizeAlerts(alerts.data ?? []);
  const currentProject = useQuery({
    queryKey: ["project", projectId],
    enabled: !!projectId,
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects/{project_id}", {
        params: { path: { project_id: projectId! } },
      });
      if (error) throw error;
      return data;
    },
  });
  // Avoid a hydration flash: zustand-persist rehydrates after first render.
  const hydrated = useSyncExternalStore(
    (onChange) => useAuth.persist.onFinishHydration(onChange),
    () => useAuth.persist.hasHydrated(),
    () => false,
  );

  useEffect(() => {
    if (hydrated && !refreshToken && !signedOut.current) router.replace(loginHref(pathname));
  }, [hydrated, refreshToken, router, pathname]);

  // FR-16.6 "viewing what" presence: report the current section on every
  // route change. A no-op when no socket subscription exists yet (e.g. on
  // Home, outside any project) — setSection still records it for once one
  // opens.
  useEffect(() => {
    studioSocket.setSection(sectionFromPath(pathname));
  }, [pathname]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!isPaletteShortcut(e)) return;
      e.preventDefault();
      setPalette((cur) => (cur ? null : "all"));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // First run inside a project: walk the shell once per user, then never again
  // unless they ask for it from the palette. Deferred a tick so this doesn't
  // set state synchronously within the effect that reacts to it.
  useEffect(() => {
    if (!projectId || !user || hasSeenTour(user.id, localStorage)) return;
    const id = setTimeout(() => setShowTour(true), 0);
    return () => clearTimeout(id);
  }, [projectId, user]);

  function finishTour() {
    setShowTour(false);
    if (user) markTourSeen(user.id, localStorage);
  }

  // A prompt handed to the AI (palette, overview cards) opens the overlay.
  useEffect(
    () =>
      useAgentInbox.subscribe((state, previous) => {
        if (state.prompt && state.prompt !== previous.prompt && window.matchMedia(NARROW).matches) {
          setSheetOpen(true);
        }
      }),
    [],
  );

  // Focus goes into the overlay on open and back to its button on close. Done
  // after commit: until then the button is still inert and cannot take focus.
  // Declared before the route effect so that `main` wins on navigation.
  useEffect(() => {
    if (sheetActive) closeButtonRef.current?.focus();
    else if (wasSheetOpen.current) agentButtonRef.current?.focus();
    wasSheetOpen.current = sheetActive;
  }, [sheetActive]);

  useEffect(() => {
    if (!sheetActive) return;
    const onKey = (e: KeyboardEvent) => {
      // The palette and tour sit above the overlay and handle their own Escape.
      if (e.key === "Escape" && !e.defaultPrevented) setSheetOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sheetActive]);

  // Focus management for the SPA route changes App Router doesn't announce on
  // its own (NFR-5): move focus to the main landmark so screen-reader and
  // keyboard users land somewhere sensible, skipping the initial page load
  // (where default document focus is fine) and while a modal owns focus. Keyed
  // on `pathname` alone — closing the palette or tour must not re-fire this
  // and steal focus back from wherever *they* just restored it to.
  const isFirstRender = useRef(true);
  useEffect(() => {
    if (isFirstRender.current) {
      isFirstRender.current = false;
      return;
    }
    if (palette || showTour) return;
    mainRef.current?.focus();
  // eslint-disable-next-line react-hooks/exhaustive-deps -- see comment above
  }, [pathname]);

  if (!hydrated || !refreshToken) return null;

  return (
    // Exactly the window's height and clipped, so the document never scrolls: the
    // in-flow skip link would otherwise add to it, and so would `sr-only` text.
    <div className="relative flex h-screen flex-col overflow-clip max-md:h-dvh">
      {/* Deliberately not the shared `sr-only` utility: `<body>` is a flex
          container (see app/layout.tsx), and Chromium orders sequential focus
          navigation within a flex container by layout position — an
          out-of-flow (position: absolute) flex item, which is what sr-only
          produces, gets pushed to the end of that order and Tab skips over it
          entirely. Staying in normal flow while hidden (clipped to 1px, no
          `absolute`) keeps it the first tab stop; only the focused state pops
          out via `fixed`. Every visual class here is focus-gated: unconditional
          padding would force the box past its 1px clip regardless. */}
      <a
        href="#main-content"
        inert={sheetActive}
        onClick={() => mainRef.current?.focus()}
        className="block h-px w-px overflow-hidden whitespace-nowrap focus:fixed focus:top-2 focus:left-2 focus:z-60 focus:h-auto focus:w-auto focus:overflow-visible focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-sm focus:font-medium focus:whitespace-normal focus:text-white"
      >
        Skip to main content
      </a>
      <div className="flex min-h-0 flex-1 flex-col">
        <header
          inert={sheetActive}
          className="flex h-14 shrink-0 items-center justify-between border-b border-white/8 bg-surface/60 px-4 backdrop-blur max-md:gap-2 max-md:px-3"
        >
          <Link href="/" className="flex items-center gap-2 max-md:shrink-0">
            <span className="text-primary">◆</span>
            <span className="text-sm font-semibold tracking-wide text-fg max-md:sr-only">
              ID-Torch
            </span>
          </Link>
          <div className="flex items-center gap-3 max-md:min-w-0 max-md:gap-1 max-md:whitespace-nowrap">
            {projectId && (
              <button
                data-tour="switcher"
                onClick={() => setPalette("projects")}
                title="Switch project"
                className="max-w-48 truncate rounded-md px-2 max-md:min-w-0 py-1 text-sm text-fg-secondary transition-colors hover:bg-white/5 hover:text-fg"
              >
                {currentProject.data?.name ?? "…"} <span aria-hidden>▾</span>
              </button>
            )}
            <button
              data-tour="palette"
              onClick={() => setPalette("all")}
              title="Search and commands"
              className="flex items-center gap-2 rounded-md border border-white/10 px-2.5 py-1 text-sm text-fg-muted transition-colors hover:bg-white/5 hover:text-fg"
            >
              Search
              <kbd className="rounded bg-white/8 px-1.5 text-[10px] text-fg-secondary max-md:hidden">Ctrl K</kbd>
            </button>
            {/* Hidden, not unmounted, on phones: its subscription marks us present. */}
            {projectId && (
              <div className="hidden md:contents">
                <PresenceDots projectId={projectId} />
              </div>
            )}
            {projectId && (
              <button
                ref={agentButtonRef}
                data-tour="agent"
                onClick={toggleAgent}
                title="Toggle AI panel"
                aria-label={isNarrow ? "Ask AI, open panel" : undefined}
                aria-expanded={isNarrow ? sheetOpen : undefined}
                className={`rounded-md px-2 py-1 text-sm transition-colors ${
                  panelVisible ? "text-primary" : "text-fg-muted hover:text-fg"
                }`}
              >
                ✦ <span className="lg:hidden">Ask </span>AI
              </button>
            )}
            <button
              data-tour="learn"
              onClick={() => toggleLearning.mutate()}
              disabled={toggleLearning.isPending}
              aria-pressed={learning}
              title="Learning mode: explain layers and concepts as you build"
              className={`rounded-md px-2 py-1 text-sm transition-colors ${
                learning ? "bg-accent/15 text-accent" : "text-fg-muted hover:text-fg"
              }`}
            >
              ◎<span className="max-md:sr-only"> Learn</span>
            </button>
            <span className="text-sm text-fg-secondary max-md:hidden">{user?.name}</span>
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

        <div className="flex min-h-0 flex-1 max-md:flex-col">
          <nav
            data-tour="rail"
            inert={sheetActive}
            className="flex shrink-0 items-center border-white/8 bg-surface/40 max-md:border-b max-md:p-1 md:w-16 md:flex-col md:gap-1 md:border-r md:py-4"
          >
            {RAIL.map((item) => {
              const href = item.global ? item.href("") : projectId ? item.href(projectId) : null;
              const badge = item.segment === "deploy" ? alertBadge : null;
              if (!href) {
                return (
                  <div
                    key={item.label}
                    title={`${item.label} — open a project first`}
                    className="flex size-11 cursor-not-allowed flex-col max-md:min-w-0 max-md:flex-1 items-center justify-center rounded-lg text-lg text-fg-muted/40"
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
                  title={badge ? `${item.label} — ${badge.description}` : item.label}
                  aria-label={badge ? `${item.label}, ${badge.description}` : item.label}
                  className={`flex size-11 flex-col items-center justify-center rounded-lg text-lg transition-colors max-md:min-w-0 max-md:flex-1 ${
                    pathname === href
                      ? "bg-primary/15 text-primary"
                      : "text-fg-muted hover:bg-white/5 hover:text-fg"
                  }`}
                >
                  <span aria-hidden className="relative">
                    {item.icon}
                    {badge && (
                      <span
                        className={`absolute -top-1.5 -right-2.5 flex min-w-4 items-center justify-center rounded-full px-1 text-[9px] font-semibold leading-4 text-white ${
                          badge.tone === "danger"
                            ? "bg-danger"
                            : badge.tone === "warning"
                              ? "bg-warning"
                              : "bg-primary"
                        }`}
                      >
                        {badge.label}
                      </span>
                    )}
                  </span>
                  <span className="text-[9px]">{item.label}</span>
                </Link>
              );
            })}
          </nav>
          <main
            id="main-content"
            ref={mainRef}
            tabIndex={-1}
            inert={sheetActive}
            className="relative flex-1 overflow-y-auto overflow-x-hidden p-6 focus:outline-none max-md:p-4"
          >
            {children}
          </main>
          {/* One instance, shown and hidden with CSS so the conversation, draft
              and reply in progress survive closing it. */}
          {projectId && (
            <aside
              role={sheetActive ? "dialog" : undefined}
              aria-modal={sheetActive || undefined}
              aria-label={sheetActive ? "AI panel" : undefined}
              className={`flex-col overflow-clip border-white/8 max-lg:fixed max-lg:inset-0 max-lg:z-40 max-lg:bg-surface lg:relative lg:w-100 lg:shrink-0 lg:border-l lg:bg-surface/40 ${
                sheetOpen ? "max-lg:flex" : "max-lg:hidden"
              } ${agentOpen ? "lg:flex" : "lg:hidden"}`}
            >
              <div className="flex shrink-0 justify-end border-b border-white/8 px-2 py-1.5 lg:hidden">
                <button
                  ref={closeButtonRef}
                  onClick={() => setSheetOpen(false)}
                  aria-label="Close AI panel"
                  className="rounded-md px-3 py-1.5 text-sm text-fg-secondary hover:bg-white/5 hover:text-fg"
                >
                  Close ✕
                </button>
              </div>
              <div className="min-h-0 flex-1">
                <AgentPanel projectId={projectId} visible={panelVisible} />
              </div>
            </aside>
          )}
        </div>
        {palette && (
          <CommandPalette
            mode={palette}
            projectId={projectId}
            onClose={() => setPalette(null)}
            actions={{
              learning,
              agentOpen: panelVisible,
              toggleAgent,
              toggleLearning: () => toggleLearning.mutate(),
              signOut: () => {
                signedOut.current = true;
                logout();
                router.replace("/login");
              },
              askAgent: (text) => useAgentInbox.getState().ask(text),
              replayTour: () => setShowTour(true),
            }}
          />
        )}
        {showTour && !palette && <Tour onDone={finishTour} />}
        <ConnectionBanner />
      </div>
    </div>
  );
}
