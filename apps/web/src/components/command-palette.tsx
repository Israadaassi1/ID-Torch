"use client";

import { useQuery } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useEffect, useId, useMemo, useRef, useState } from "react";

import { api } from "@/lib/api/client";
import { PROJECT_SECTIONS, sectionHref } from "@/lib/nav";
import { mayLeave } from "@/lib/unsaved";
import { clampIndex, filterItems, moveIndex, type PaletteItem } from "@/lib/palette";

export type PaletteActions = {
  toggleAgent: () => void;
  toggleLearning: () => void;
  signOut: () => void;
  askAgent: (text: string) => void;
  replayTour: () => void;
  learning: boolean;
  agentOpen: boolean;
};

/** ⌘K palette (docs/07-ui-ux-spec.md §3): jump anywhere, run an action, or
 * type a free-text request that is handed to the AI. Mounted only while open,
 * so query and highlight reset every time. */
export function CommandPalette({
  mode,
  projectId,
  actions,
  onClose,
}: {
  mode: "all" | "projects";
  projectId: string | null;
  actions: PaletteActions;
  onClose: () => void;
}) {
  const router = useRouter();
  const listId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);

  const projects = useQuery({
    queryKey: ["projects"],
    queryFn: async () => {
      const { data, error } = await api.GET("/api/v1/projects");
      if (error) throw error;
      return data;
    },
  });

  // Return focus to whatever opened the palette.
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    inputRef.current?.focus();
    return () => opener?.focus?.();
  }, []);

  const go = (href: string) => () => {
    if (mayLeave()) router.push(href);
  };

  const items = useMemo<PaletteItem[]>(() => {
    const projectItems: PaletteItem[] = (projects.data ?? []).map((p) => ({
      id: `project:${p.id}`,
      label: `Open ${p.name}`,
      group: "Projects",
      keywords: p.name,
      hint: p.id === projectId ? "current" : p.role,
      run: go(`/p/${p.id}`),
    }));
    if (mode === "projects") return projectItems;

    const nav: PaletteItem[] = [
      { id: "nav:home", label: "All projects", group: "Navigate", keywords: "home", run: go("/") },
    ];
    if (projectId) {
      nav.push({
        id: "nav:overview",
        label: "Project overview",
        group: "Navigate",
        keywords: "activity members team invite",
        run: go(`/p/${projectId}`),
      });
      for (const s of PROJECT_SECTIONS) {
        nav.push({
          id: `nav:${s.segment}`,
          label: s.label,
          group: "Navigate",
          keywords: s.keywords,
          run: go(sectionHref(projectId, s.segment)),
        });
      }
    }

    const acts: PaletteItem[] = [];
    if (projectId) {
      acts.push({
        id: "act:agent",
        label: actions.agentOpen ? "Hide AI panel" : "Show AI panel",
        group: "Actions",
        keywords: "assistant chat",
        run: actions.toggleAgent,
      });
      acts.push({
        id: "act:tour",
        label: "Replay onboarding tour",
        group: "Actions",
        keywords: "help guide walkthrough intro",
        run: actions.replayTour,
      });
    }
    acts.push(
      {
        id: "act:learning",
        label: actions.learning ? "Turn learning mode off" : "Turn learning mode on",
        group: "Actions",
        keywords: "explain teach tutor",
        run: actions.toggleLearning,
      },
      { id: "act:signout", label: "Sign out", group: "Actions", keywords: "log out", run: actions.signOut },
    );
    return [...nav, ...projectItems, ...acts];
  // `go` only closes over the stable router.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projects.data, projectId, mode, actions.agentOpen, actions.learning]);

  const results = useMemo(() => {
    const matched = filterItems(items, query);
    const text = query.trim();
    // Free text always has somewhere to go: the AI, when a project is open.
    if (mode === "all" && text && projectId) {
      matched.push({
        id: "ask",
        label: `Ask AI: ${text}`,
        group: "Ask AI",
        run: () => actions.askAgent(text),
      });
    }
    return matched;
  }, [items, query, mode, projectId, actions]);

  const active = clampIndex(index, results.length);

  function choose(item: PaletteItem | undefined) {
    if (!item) return;
    onClose();
    item.run();
  }

  function onKeyDown(e: React.KeyboardEvent) {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      setIndex(moveIndex(active, e.key === "ArrowDown" ? 1 : -1, results.length));
    } else if (e.key === "Enter") {
      e.preventDefault();
      choose(results[active]);
    } else if (e.key === "Tab") {
      e.preventDefault(); // the input is the only control; keep focus in the dialog
    }
  }

  // Keep the highlighted row scrolled into view.
  useEffect(() => {
    document.getElementById(`${listId}-${active}`)?.scrollIntoView({ block: "nearest" });
  }, [active, listId]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 px-4 pt-[15vh] backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={mode === "projects" ? "Switch project" : "Command palette"}
        onKeyDown={onKeyDown}
        className="w-full max-w-xl overflow-hidden rounded-xl border border-white/10 bg-surface/95 shadow-2xl backdrop-blur-xl"
      >
        <input
          ref={inputRef}
          role="combobox"
          aria-expanded="true"
          aria-controls={listId}
          aria-activedescendant={results.length ? `${listId}-${active}` : undefined}
          aria-autocomplete="list"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setIndex(0);
          }}
          placeholder={
            mode === "projects"
              ? "Switch to a project…"
              : projectId
                ? "Go to, run an action, or ask the AI…"
                : "Go to a project or run an action…"
          }
          className="w-full border-b border-white/8 bg-transparent px-4 py-3.5 text-sm text-fg placeholder:text-fg-muted focus:outline-none"
        />
        <ul id={listId} role="listbox" className="max-h-80 overflow-y-auto p-2">
          {results.map((item, i) => {
            const header = item.group !== results[i - 1]?.group;
            return (
              <li key={item.id} role="presentation">
                {header && (
                  <p className="px-2 pt-2 pb-1 text-[11px] font-medium uppercase tracking-wide text-fg-muted">
                    {item.group}
                  </p>
                )}
                <div
                  id={`${listId}-${i}`}
                  role="option"
                  aria-selected={i === active}
                  onMouseMove={() => setIndex(i)}
                  onClick={() => choose(item)}
                  className={`flex cursor-pointer items-center justify-between gap-3 rounded-lg px-3 py-2 text-sm ${
                    i === active ? "bg-primary/15 text-primary" : "text-fg-secondary"
                  }`}
                >
                  <span className="truncate">{item.label}</span>
                  {item.hint && <span className="shrink-0 text-xs text-fg-muted">{item.hint}</span>}
                </div>
              </li>
            );
          })}
          {results.length === 0 && (
            <li role="presentation" className="px-3 py-6 text-center text-sm text-fg-muted">
              {mode === "projects"
                ? projects.isLoading
                  ? "Loading projects…"
                  : "No matching projects."
                : query.trim() && !projectId
                  ? "No match. Open a project to ask the AI."
                  : "No results."}
            </li>
          )}
        </ul>
        <div className="flex items-center justify-between border-t border-white/8 px-4 py-2 text-[11px] text-fg-muted">
          <span>↑↓ navigate · ↵ select · esc close</span>
          <span>{projectId ? "Free text goes to the AI" : ""}</span>
        </div>
      </div>
    </div>
  );
}
