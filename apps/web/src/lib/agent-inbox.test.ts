import { beforeEach, describe, expect, it } from "vitest";

import { useAgentInbox } from "./agent-inbox";

beforeEach(() => useAgentInbox.setState({ panelOpen: true, prompt: null }));

describe("useAgentInbox", () => {
  it("queues a trimmed prompt and opens a closed panel", () => {
    useAgentInbox.getState().setPanelOpen(false);
    useAgentInbox.getState().ask("  build a cnn  ");
    expect(useAgentInbox.getState().prompt).toBe("build a cnn");
    expect(useAgentInbox.getState().panelOpen).toBe(true);
  });

  it("ignores blank prompts without touching the panel", () => {
    useAgentInbox.getState().setPanelOpen(false);
    useAgentInbox.getState().ask("   ");
    expect(useAgentInbox.getState().prompt).toBeNull();
    expect(useAgentInbox.getState().panelOpen).toBe(false);
  });

  it("clears the mailbox and toggles the panel", () => {
    useAgentInbox.getState().ask("hi");
    useAgentInbox.getState().clear();
    expect(useAgentInbox.getState().prompt).toBeNull();
    useAgentInbox.getState().togglePanel();
    expect(useAgentInbox.getState().panelOpen).toBe(false);
  });
});
