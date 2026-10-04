"use client";

import { create } from "zustand";

/** Shared state for the AI panel: whether it is docked open, plus a one-slot
 * mailbox that lets anything in the app (command palette, overview cards)
 * hand it a prompt. The panel owns the conversation and consumes the prompt. */
type AgentInbox = {
  panelOpen: boolean;
  prompt: string | null;
  setPanelOpen: (open: boolean) => void;
  togglePanel: () => void;
  /** Queue a prompt and make sure the panel is open to receive it. */
  ask: (text: string) => void;
  clear: () => void;
};

export const useAgentInbox = create<AgentInbox>((set) => ({
  panelOpen: true,
  prompt: null,
  setPanelOpen: (open) => set({ panelOpen: open }),
  togglePanel: () => set((s) => ({ panelOpen: !s.panelOpen })),
  ask: (text) => {
    const prompt = text.trim();
    if (prompt) set({ prompt, panelOpen: true });
  },
  clear: () => set({ prompt: null }),
}));
